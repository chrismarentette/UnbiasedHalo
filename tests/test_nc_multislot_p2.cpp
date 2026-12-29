// tests/test_nc_multislot_p2.cpp - Host-only unit, concurrency, and source-wiring test for
// strata-nemochonk Multi-Slot Phase 2 TRUE concurrent decode dropping gen_mu (unbiased-halo:6ebafa).
//
// Zero CUDA/HIP dependencies; compiles cleanly under both g++-15 and clang++-21 with:
//   -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -pthread
//
// Planted negative controls (each MUST exit non-zero / RED):
//   -DSTRATA_NEGCTL_NC_GRAPH_KEY_NO_SLOT   omit slot_id from segment graph key
//   -DSTRATA_NEGCTL_NC_SLOT_ALLOC_RACE     bypass mutex in NcSlotAllocator
#include "nc_multislot.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#ifndef NC_SRC_DIR
#define NC_SRC_DIR "third_party/strata-nemochonk/src/nemochonk"
#endif

namespace {

int g_passed = 0;
int g_failed = 0;
std::atomic<int> g_atomic_failed{0};

void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL [%s]\n", name);
    }
}

using strata::nemochonk::NcAtomicExpertLru;
using strata::nemochonk::NcSlotAllocator;
using strata::nemochonk::nc_make_check_batch_prompts;
using strata::nemochonk::nc_make_segment_graph_key;

void test_graph_key_per_slot_disjoint() {
    std::unordered_set<uint64_t> keys;
    int expected = 0;
    for (int slot = 0; slot < 8; ++slot) {
        for (int b = 0; b < 40; ++b) {
            for (int chunk = 1; chunk <= 6; ++chunk) {
                for (int rec = 0; rec <= 1; ++rec) {
                    for (int q8 = 0; q8 <= 1; ++q8) {
                        const uint64_t k = nc_make_segment_graph_key(slot, b, chunk, rec != 0, q8 != 0);
                        keys.insert(k);
                        ++expected;
                    }
                }
            }
        }
    }
    check(static_cast<int>(keys.size()) == expected, "graph_key_all_slots_disjoint");
    check(nc_make_segment_graph_key(0, 5, 1, false, true) !=
              nc_make_segment_graph_key(1, 5, 1, false, true),
          "graph_key_slot0_vs_slot1_distinct");
    check(nc_make_segment_graph_key(0, 5, 1, false, true) !=
              nc_make_segment_graph_key(0, 5, 1, true, true),
          "graph_key_hist_flag_distinct");
    check(nc_make_segment_graph_key(0, 5, 1, false, false) !=
              nc_make_segment_graph_key(0, 5, 1, false, true),
          "graph_key_q8_flag_distinct");
}

void test_slot_allocator_exhaustion_and_prefix() {
    std::vector<std::vector<int>> stoks = {{1, 10, 20, 30}, {1, 50, 60, 70}};
    NcSlotAllocator alloc(2);
    const int p_a[] = {1, 10, 20, 30, 40};
    const int p_b[] = {1, 50, 60, 70, 80};
    const int p_c[] = {1, 99, 98};

    const int s0 = alloc.try_acquire(stoks, p_a, 5, false);
    check(s0 == 0, "alloc_picks_matching_idle_slot0");
    check(alloc.is_busy(0) && !alloc.is_busy(1), "alloc_marks_only_slot0_busy");

    // Even though prompt matches busy slot 0, allocator MUST pick idle slot 1.
    const int s1 = alloc.try_acquire(stoks, p_a, 5, false);
    check(s1 == 1, "alloc_skips_busy_slot0_picks_idle_slot1");
    check(alloc.busy_count() == 2, "alloc_busy_count_2");

    // Exhausted -> returns -1 (HTTP 503).
    const int s_full = alloc.try_acquire(stoks, p_b, 5, false);
    check(s_full == -1, "alloc_exhausted_returns_neg1_for_503");

    alloc.release(s0);
    check(!alloc.is_busy(0) && alloc.is_busy(1), "alloc_release_slot0");

    const int s_re = alloc.try_acquire(stoks, p_c, 3, false);
    check(s_re == 0, "alloc_reacquires_released_slot0");
    alloc.release(s1);
    alloc.release(s_re);
    check(alloc.busy_count() == 0, "alloc_all_released");
}

void test_slot_allocator_concurrent_stress() {
    constexpr int kSlots = 4;
    constexpr int kThreads = 8;
    constexpr int kIters = 8000;
    NcSlotAllocator alloc(kSlots);
    std::array<std::atomic<int>, kSlots> in_use{};
    std::atomic<int> acquired_ok{0};
    std::atomic<int> rejected_503{0};
    std::atomic<int> double_claims{0};
    std::atomic<int> bad_id{0};
    std::vector<std::vector<int>> stoks(kSlots, {1, 2, 3});
    const int prompt[] = {1, 2, 3, 4};

    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            for (int i = 0; i < kIters; ++i) {
                const int sid = alloc.try_acquire(stoks, prompt, 4, (i & 7) == 0);
                if (sid < 0) {
                    rejected_503.fetch_add(1, std::memory_order_relaxed);
                    if ((i & 15) == 0) std::this_thread::yield();
                    continue;
                }
                if (sid >= kSlots) {
                    bad_id.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                const int prev = in_use[static_cast<size_t>(sid)].exchange(1, std::memory_order_acq_rel);
                if (prev != 0) {
                    double_claims.fetch_add(1, std::memory_order_relaxed);
                    g_atomic_failed.fetch_add(1, std::memory_order_relaxed);
                }
                acquired_ok.fetch_add(1, std::memory_order_relaxed);
                // Keep slot claimed briefly to provoke contention races under negctl.
                volatile int spin = 0;
                for (int j = 0; j < 20 + (t & 7) * 3; ++j) spin += j;
                (void)spin;
                in_use[static_cast<size_t>(sid)].store(0, std::memory_order_release);
                alloc.release(sid);
            }
        });
    }
    for (auto& th : threads) th.join();

    check(bad_id.load() == 0, "alloc_stress_no_bad_id");
    check(double_claims.load() == 0 && g_atomic_failed.load() == 0, "alloc_stress_zero_double_claims");
    check(acquired_ok.load() > 0, "alloc_stress_acquired_some");
    check(alloc.busy_count() == 0, "alloc_stress_drained_to_zero");
}

void test_atomic_expert_lru_stress() {
    constexpr int kVramSlots = 32;
    constexpr int kThreads = 8;
    constexpr int kIters = 4000;
    NcAtomicExpertLru lru(kVramSlots);
    std::atomic<uint64_t> max_ts{0};
    std::atomic<size_t> drained{0};

    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            for (int i = 0; i < kIters; ++i) {
                const int sl = (t * 7 + i) % kVramSlots;
                const uint64_t ts = lru.touch_slot(sl);
                uint64_t prev = max_ts.load(std::memory_order_relaxed);
                while (ts > prev && !max_ts.compare_exchange_weak(prev, ts, std::memory_order_relaxed)) {}
                (void)lru.read_slot_ts((sl + 1) % kVramSlots);
                if ((i & 15) == 0) (void)lru.try_enqueue_promo(100 + t * 100 + (i % 64), sl);
                if ((i & 63) == 0) drained.fetch_add(lru.drain_promos(), std::memory_order_relaxed);
            }
        });
    }
    for (auto& th : threads) th.join();
    drained.fetch_add(lru.drain_promos(), std::memory_order_relaxed);

    check(lru.clock.load(std::memory_order_relaxed) >= static_cast<uint64_t>(kThreads * kIters),
          "lru_clock_monotonic_all_touches_counted");
    check(max_ts.load(std::memory_order_relaxed) > 0, "lru_max_ts_positive");
    check(drained.load(std::memory_order_relaxed) > 0, "lru_promos_enqueued_and_drained");
}

void test_check_batch_prompts_n_gt_2() {
    for (int n : {2, 3, 4, 8}) {
        const auto prompts = nc_make_check_batch_prompts(n, 262144, 4096, 1);
        check(static_cast<int>(prompts.size()) == n, "check_batch_prompt_count_matches_N");
        std::set<std::vector<int>> uniq;
        bool bounds_ok = true;
        for (const auto& p : prompts) {
            if (p.size() < 4 || p[0] != 1) bounds_ok = false;
            for (size_t i = 1; i < p.size(); ++i) {
                if (p[i] < 0 || p[i] >= 262144) bounds_ok = false;
            }
            uniq.insert(p);
        }
        check(bounds_ok, "check_batch_prompts_valid_bos_and_range");
        check(static_cast<int>(uniq.size()) == n, "check_batch_prompts_all_distinct");
    }
}

std::string slurp(const std::string& path) {
    std::ifstream ifs(path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void test_source_wiring_phase2() {
    const std::string base = NC_SRC_DIR;
    const std::string eng_hpp = slurp(base + "/nc_engine.hpp");
    const std::string eng_cu = slurp(base + "/nc_engine.cu");
    const std::string http_hpp = slurp(base + "/nc_http_server.hpp");
    const std::string main_cpp = slurp(base + "/nc_main.cpp");
    const std::string ms_hpp = slurp(base + "/nc_multislot.hpp");
    const std::string kern_cu = slurp(base + "/nc_kernels.cu");

    // 1. Per-slot stream + cublas + decode-sized arena + prefill mutex.
    check(eng_cu.find("std::vector<std::unique_ptr<GpuCtx>> dec_ctxs;") != std::string::npos,
          "engine_has_per_slot_dec_ctxs");
    check(eng_cu.find("kDecodeArenaMaxT = 6") != std::string::npos,
          "engine_has_decode_arena_cap");
    check(eng_cu.find("std::mutex prefill_mu;") != std::string::npos,
          "engine_has_prefill_mu");
    check(eng_cu.find("std::shared_mutex graph_rw_mu;") != std::string::npos,
          "engine_has_graph_rw_mu");
    check(eng_cu.find("std::mutex conv_mu;") != std::string::npos,
          "engine_has_conv_mu");
    check(eng_cu.find("std::mutex cpu_pool_mu;") != std::string::npos,
          "engine_has_cpu_pool_mu");
    check(eng_cu.find("std::mutex peer_mu;") != std::string::npos,
          "engine_has_peer_mu");
    check(eng_cu.find("std::mutex elastic_mu;") != std::string::npos,
          "engine_has_elastic_mu");
    check(eng_cu.find("std::mutex public_sync_mu;") != std::string::npos,
          "engine_has_public_sync_mu");

    // 2. Per-slot CUDA/HIP graph key + per-slot capturing flag + per-slot skip_mtp_update.
    check(eng_cu.find("nc_make_segment_graph_key(slot_id, b, chunk, sl.record_gdp_hist, dec_q8)") != std::string::npos,
          "engine_uses_nc_make_segment_graph_key");
    check(eng_cu.find("bool capturing = false; // per-slot") != std::string::npos,
          "engine_has_per_slot_capturing");
    check(eng_cu.find("bool skip_mtp_update = false;") != std::string::npos,
          "engine_has_per_slot_skip_mtp_update");
    check(eng_cu.find("m.loaded = false;") == std::string::npos,
          "engine_no_global_mtp_loaded_mutation");

    // 3. Atomic/mutexed expert LRU.
    check(eng_cu.find("lru_clock = std::make_unique<std::atomic<uint64_t>>(0);") != std::string::npos,
          "engine_has_atomic_lru_clock");
    check(eng_cu.find("lru_mu = std::make_unique<std::mutex>();") != std::string::npos,
          "engine_has_lru_mu");
    check(eng_cu.find("promo_mu = std::make_unique<std::mutex>()") != std::string::npos,
          "engine_has_promo_mu");

    // 4. Thread-local forward token count in nc_kernels.cu (0 new __global__ kernels).
    check(kern_cu.find("static thread_local int g_nc_mxfp4_fwd_tokens = 0;") != std::string::npos,
          "kernels_thread_local_mxfp4_fwd_tokens");

    // 5. HTTP server drops gen_mu, uses NcSlotAllocator + HTTP 503 + per-slot prefill cb + monotonic metrics.
    check(http_hpp.find("gen_mu") == std::string::npos, "http_no_gen_mu");
    check(http_hpp.find("NcSlotAllocator") != std::string::npos, "http_has_slot_allocator");
    check(http_hpp.find("503, \"Service Unavailable\"") != std::string::npos, "http_returns_503_when_full");
    check(http_hpp.find("Retry-After: 1") != std::string::npos, "http_503_has_retry_after");
    check(http_hpp.find("set_prefill_progress_cb_slot(") != std::string::npos, "http_uses_per_slot_prefill_cb");
    check(http_hpp.find("spec_draft_total.fetch_add(") != std::string::npos, "http_metrics_monotonic_draft_sum");
    check(http_hpp.find("spec_accept_total.fetch_add(") != std::string::npos, "http_metrics_monotonic_accept_sum");
    check(http_hpp.find("getenv(") == std::string::npos, "http_zero_env_reads");
    check(ms_hpp.find("getenv(") == std::string::npos, "multislot_zero_env_reads");

    // 6. 6cc0d7 P2 nits fixed: unload syncs g.stream & per-slot streams before slots.clear(); N>2 prompts.
    const size_t unload_pos = eng_cu.find("void NcEngine::unload()");
    const size_t clear_pos = eng_cu.find("impl_->slots.clear();", unload_pos);
    const std::string unload_body = (unload_pos != std::string::npos && clear_pos != std::string::npos)
                                        ? eng_cu.substr(unload_pos, clear_pos - unload_pos)
                                        : std::string();
    check(unload_body.find("cudaStreamSynchronize(g.stream)") != std::string::npos,
          "unload_syncs_g_stream_before_slots_clear");
    check(unload_body.find("sp->dec_ctxs[gi]->stream") != std::string::npos,
          "unload_syncs_slot_streams_before_slots_clear");
    check(main_cpp.find("nc_make_check_batch_prompts(") != std::string::npos,
          "main_extends_check_batch_for_n_gt_2");
    check(!eng_hpp.empty(), "engine_hpp_readable");
}

}  // namespace

int main() {
    test_graph_key_per_slot_disjoint();
    test_slot_allocator_exhaustion_and_prefix();
    test_slot_allocator_concurrent_stress();
    test_atomic_expert_lru_stress();
    test_check_batch_prompts_n_gt_2();
    test_source_wiring_phase2();
    std::printf("nc_multislot_p2: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0 && g_atomic_failed.load() == 0) ? 0 : 1;
}
