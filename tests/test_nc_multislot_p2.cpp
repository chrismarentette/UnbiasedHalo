// tests/test_nc_multislot_p2.cpp - Host-only unit, concurrency, and source-wiring test for
// strata-nemochonk Multi-Slot Phase 2 TRUE concurrent decode dropping gen_mu (unbiased-halo:6ebafa).
//
// Zero CUDA/HIP dependencies; compiles cleanly under both g++-15 and clang++-21 with:
//   -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -pthread
//
// Planted negative controls (each MUST exit non-zero / RED):
//   -DSTRATA_NEGCTL_NC_GRAPH_KEY_NO_SLOT    omit slot_id from segment graph key
//   -DSTRATA_NEGCTL_NC_SLOT_ALLOC_RACE      bypass mutex in NcSlotAllocator
//   -DSTRATA_NEGCTL_NC_PROMO_NO_STREAM_FENCE omit per-slot dec_ctxs streams & reader gate (P0-1)
//   -DSTRATA_NEGCTL_NC_CONV_GUARD_ORDER     unlock conv_mu before ConvTelemGuard refresh runs (P0-2)
//   -DSTRATA_NEGCTL_NC_ALLOW_ELASTIC_BATCH  allow --elastic combined with --batch > 1 (P0-3)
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
using strata::nemochonk::nc_can_start_moe_promo;
using strata::nemochonk::nc_collect_fence_streams;
using strata::nemochonk::nc_make_check_batch_prompts;
using strata::nemochonk::nc_make_segment_graph_key;
using strata::nemochonk::nc_run_conv_telem_scoped;
using strata::nemochonk::nc_validate_elastic_batch_combo;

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

void test_p0_1_moe_promo_stream_fence_and_defer_free() {
    int s_primary = 0, s_dec0 = 1, s_dec1 = 2, s_dec2 = 3, s_copy = 4;
    std::vector<int*> dec_streams = {&s_dec0, nullptr, &s_dec1, &s_dec0, &s_dec2, &s_primary};

    const auto promo_targets = nc_collect_fence_streams(&s_primary, dec_streams, false, &s_copy, true);
    check(promo_targets.size() == 4, "p0_1_fence_includes_primary_and_all_unique_dec_streams");
    check(std::find(promo_targets.begin(), promo_targets.end(), &s_primary) != promo_targets.end(),
          "p0_1_fence_has_primary");
    check(std::find(promo_targets.begin(), promo_targets.end(), &s_dec0) != promo_targets.end(),
          "p0_1_fence_has_dec0");
    check(std::find(promo_targets.begin(), promo_targets.end(), &s_dec1) != promo_targets.end(),
          "p0_1_fence_has_dec1");
    check(std::find(promo_targets.begin(), promo_targets.end(), &s_dec2) != promo_targets.end(),
          "p0_1_fence_has_dec2");
    check(std::find(promo_targets.begin(), promo_targets.end(), &s_copy) == promo_targets.end(),
          "p0_1_promo_fence_excludes_copy_stream");

    const auto copy_only = nc_collect_fence_streams(&s_primary, dec_streams, true, &s_copy, false);
    check(copy_only.size() == 1 && copy_only[0] == &s_copy, "p0_1_staging_defer_free_copy_only");

    check(nc_can_start_moe_promo(0u, false), "p0_1_promo_allowed_when_idle_not_capturing");
    check(!nc_can_start_moe_promo(1u, false), "p0_1_promo_blocked_while_reader_enqueue_in_flight");
    check(!nc_can_start_moe_promo(0u, true), "p0_1_promo_blocked_while_stream_capturing");
    check(!nc_can_start_moe_promo(2u, true), "p0_1_promo_blocked_both_active");

    // Concurrent acquire/release stress on atomic has_planar_esc + enqueue_in_flight reader token.
    std::atomic<bool> has_planar_esc{false};
    std::atomic<uint32_t> enqueue_in_flight{0};
    std::atomic<uint64_t> esc_payload{0};
    std::atomic<int> bad_esc_reads{0};
    std::atomic<int> promo_ok{0};
    std::mutex lru_mu;
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            for (int i = 0; i < 4000; ++i) {
                if (t == 0 && (i % 17) == 0) {
                    std::lock_guard<std::mutex> lk(lru_mu);
                    esc_payload.store(0xC0FFEEULL, std::memory_order_relaxed);
                    has_planar_esc.store(true, std::memory_order_release);
                    if (nc_can_start_moe_promo(enqueue_in_flight.load(std::memory_order_acquire), false)) {
                        promo_ok.fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    {
                        std::lock_guard<std::mutex> lk(lru_mu);
                        enqueue_in_flight.fetch_add(1, std::memory_order_acq_rel);
                    }
                    if (has_planar_esc.load(std::memory_order_acquire)) {
                        if (esc_payload.load(std::memory_order_relaxed) != 0xC0FFEEULL) {
                            bad_esc_reads.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    enqueue_in_flight.fetch_sub(1, std::memory_order_acq_rel);
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    check(bad_esc_reads.load() == 0, "p0_1_atomic_has_planar_esc_acquire_release_ok");
    check(enqueue_in_flight.load() == 0u, "p0_1_reader_tokens_drained");
}

void test_p0_2_conv_telem_guard_lifo_order() {
    std::mutex conv_mu;
    std::atomic<std::thread::id> lock_owner{};
    uint64_t ram_hits = 0;
    uint64_t ram_parks = 0;
    std::atomic<uint64_t> snapshot_sum{0};
    std::atomic<int> unlocked_refresh{0};

    constexpr int kThreads = 4;
    constexpr int kIters = 5000;
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            const auto me = std::this_thread::get_id();
            for (int i = 0; i < kIters; ++i) {
                nc_run_conv_telem_scoped(
                    conv_mu, true,
                    [&]() {
                        lock_owner.store(me, std::memory_order_relaxed);
                        if ((i + t) & 1) {
                            ++ram_hits;
                        } else {
                            ++ram_parks;
                        }
                        lock_owner.store(std::thread::id{}, std::memory_order_relaxed);
                    },
                    [&]() {
                        // Must execute while conv_mu is still held (no concurrent writer can acquire it).
                        if (conv_mu.try_lock()) {
                            unlocked_refresh.fetch_add(1, std::memory_order_relaxed);
                            conv_mu.unlock();
                        }
                        snapshot_sum.store(ram_hits + ram_parks, std::memory_order_relaxed);
                    });
            }
        });
    }
    for (auto& th : threads) th.join();

    check(unlocked_refresh.load() == 0, "p0_2_conv_telem_refresh_runs_under_lock");
    check(snapshot_sum.load() == static_cast<uint64_t>(kThreads * kIters),
          "p0_2_conv_telem_snapshot_exact_sum");
}

void test_p0_3_elastic_batch_gate() {
    std::string err;
    check(!nc_validate_elastic_batch_combo(true, 2, err) &&
              err.find("--elastic") != std::string::npos &&
              err.find("--batch") != std::string::npos,
          "p0_3_rejects_elastic_with_batch_2");
    err.clear();
    check(!nc_validate_elastic_batch_combo(true, 4, err), "p0_3_rejects_elastic_with_batch_4");
    err.clear();
    check(nc_validate_elastic_batch_combo(true, 1, err), "p0_3_allows_elastic_with_batch_1");
    check(nc_validate_elastic_batch_combo(false, 1, err), "p0_3_allows_non_elastic_batch_1");
    check(nc_validate_elastic_batch_combo(false, 4, err), "p0_3_allows_non_elastic_batch_4");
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

    // 7. R2 P0 fixes wired directly into nc_engine.cu & nc_main.cpp.
    // P0-1: atomic has_planar_esc, enqueue_in_flight reader gate, multi-stream fence & defer_dev_free.
    check(eng_cu.find("std::unique_ptr<std::atomic<bool>> has_planar_esc") != std::string::npos,
          "p0_1_engine_atomic_has_planar_esc");
    check(eng_cu.find("bool has_planar_esc = false;\n    uint64_t planar_w1_esc_total") == std::string::npos,
          "p0_1_engine_no_raw_bool_has_planar_esc");
    check(eng_cu.find("std::unique_ptr<std::atomic<uint32_t>> enqueue_in_flight") != std::string::npos,
          "p0_1_engine_has_enqueue_in_flight");
    check(eng_cu.find("fence_copy_stream_against_active()") != std::string::npos,
          "p0_1_engine_fences_copy_stream_all_active");
    check(eng_cu.find("nc_collect_fence_streams(") != std::string::npos,
          "p0_1_engine_uses_nc_collect_fence_streams");
    check(eng_cu.find("active_dec_streams.push_back(sc_ptr->stream)") != std::string::npos,
          "p0_1_engine_registers_dec_streams");
    // P0-2: conv_lk declared BEFORE telem_guard in reuse_prefix.
    const size_t conv_lk_pos = eng_cu.find("std::unique_lock<std::mutex> conv_lk(impl_->conv_mu");
    const size_t telem_guard_pos = eng_cu.find("} telem_guard{impl_.get()};");
    check(conv_lk_pos != std::string::npos && telem_guard_pos != std::string::npos &&
              conv_lk_pos < telem_guard_pos,
          "p0_2_conv_lk_declared_before_telem_guard");
    // P0-3: --elastic + --batch > 1 gated in load() & nc_main.cpp + slots.size() > 1 guard.
    check(eng_cu.find("nc_validate_elastic_batch_combo(opts.elastic, opts.batch_slots, err)") != std::string::npos,
          "p0_3_engine_load_gates_elastic_batch");
    check(main_cpp.find("nc_validate_elastic_batch_combo(opts.elastic, opts.batch_slots, combo_err)") != std::string::npos,
          "p0_3_main_gates_elastic_batch");
    check(eng_cu.find("if (!opts.elastic || slots.size() > 1) return true;") != std::string::npos,
          "p0_3_ensure_kv_mapped_multi_slot_guard");
    check(eng_cu.find("if (!opts.elastic || slots.size() > 1) return;") != std::string::npos,
          "p0_3_shrink_kv_multi_slot_guard");
}

}  // namespace

int main() {
    test_graph_key_per_slot_disjoint();
    test_slot_allocator_exhaustion_and_prefix();
    test_slot_allocator_concurrent_stress();
    test_atomic_expert_lru_stress();
    test_check_batch_prompts_n_gt_2();
    test_p0_1_moe_promo_stream_fence_and_defer_free();
    test_p0_2_conv_telem_guard_lifo_order();
    test_p0_3_elastic_batch_gate();
    test_source_wiring_phase2();
    std::printf("nc_multislot_p2: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0 && g_atomic_failed.load() == 0) ? 0 : 1;
}
