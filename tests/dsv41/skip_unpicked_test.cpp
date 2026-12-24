// Copyright (c) 2026 Peasant Smith and the Project Maya contributors
// (MIT; https://github.com/mw00/project-maya, v1.2.39, cc01646f2).
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
//
// Unit and bit-exact parity tests for DS4_SKIP_UNPICKED and DS4_READAHEAD_PICKED
// (ds4_skip_unpicked.hpp). No GPU or model required.
#include "ds4_skip_unpicked.hpp"

#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <random>
#include <thread>
#include <vector>

namespace su = strata::ds4::skip_unpicked;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void test_env_parsing() {
    // HIP defaults: file-backed ON, RAM-copied OFF
    check(su::parse_rows(nullptr, nullptr, /*is_hip=*/true) == su::kSkipFiles, "HIP default is kSkipFiles");
    check(su::parse_rows(nullptr, "256", /*is_hip=*/true) == su::kSkipFiles, "HIP default ignores DS4_SKIP_UNPICKED_ROWS");

    // CUDA defaults: DS4_SKIP_UNPICKED_ROWS or 1536
    check(su::parse_rows(nullptr, nullptr, /*is_hip=*/false) == 1536, "CUDA default is 1536");
    check(su::parse_rows(nullptr, "512", /*is_hip=*/false) == 512, "CUDA uses DS4_SKIP_UNPICKED_ROWS");
    check(su::parse_rows(nullptr, "-5", /*is_hip=*/false) == 0, "CUDA clamps negative rows to 0");

    // Explicit overrides on both HIP and CUDA
    for (bool is_hip : {false, true}) {
        check(su::parse_rows("0", nullptr, is_hip) == 0, "explicit 0 disables skip");
        check(su::parse_rows("1", nullptr, is_hip) == INT_MAX, "explicit 1 enables all chunks");
        check(su::parse_rows("2", "128", is_hip) == INT_MAX, "explicit non-zero enables all chunks");
        check(su::parse_rows("alt", nullptr, is_hip) == su::kSkipAlt, "explicit alt returns kSkipAlt");
    }

    // Resolution of kSkipFiles and kSkipAlt
    std::atomic<unsigned> ctr{0};
    bool toggled = false;
    check(su::resolve_rows(su::kSkipFiles, true, ctr, &toggled) == INT_MAX && !toggled, "kSkipFiles + file_experts -> INT_MAX");
    check(su::resolve_rows(su::kSkipFiles, false, ctr, &toggled) == 0 && !toggled, "kSkipFiles + !file_experts -> 0");
    check(su::resolve_rows(su::kSkipAlt, true, ctr, &toggled) == 0 && toggled, "alt run 0 -> off");
    check(su::resolve_rows(su::kSkipAlt, true, ctr, &toggled) == INT_MAX && toggled, "alt run 1 -> on");
    check(su::resolve_rows(su::kSkipAlt, true, ctr, &toggled) == 0 && toggled, "alt run 2 -> off");
    check(su::resolve_rows(su::kSkipAlt, true, ctr, &toggled) == INT_MAX && toggled, "alt run 3 -> on");
    check(su::resolve_rows(1536, true, ctr, &toggled) == 1536 && !toggled, "fixed threshold passthrough");

    // DS4_READAHEAD_PICKED opt-in
    check(!su::parse_readahead_picked(nullptr), "readahead_picked unset -> false");
    check(!su::parse_readahead_picked("0"), "readahead_picked 0 -> false");
    check(su::parse_readahead_picked("1"), "readahead_picked 1 -> true");
    check(su::parse_readahead_picked("3"), "readahead_picked nonzero -> true");
}

void test_skip_mask_and_routing_wait() {
    const std::vector<int> T = {512, 1536, 1537, 4096};
    const auto cuda_mask = su::make_skip_mask(T, 1536);
    check(cuda_mask == std::vector<char>({1, 1, 0, 0}), "CUDA 1536-row threshold mask");
    const auto all_mask = su::make_skip_mask(T, INT_MAX);
    check(all_mask == std::vector<char>({1, 1, 1, 1}), "INT_MAX skips all chunks");
    const auto none_mask = su::make_skip_mask(T, 0);
    check(none_mask == std::vector<char>({0, 0, 0, 0}), "0 skips no chunks");

    check(!su::must_wait_for_routing(false, 2, 0, -1, -1), "non-skipped never waits");
    check(su::must_wait_for_routing(true, 2, 0, -1, -1), "skipped waits before any routing");
    check(su::must_wait_for_routing(true, 2, 0, 1, 0), "skipped waits on layer mismatch");
    check(su::must_wait_for_routing(true, 2, 1, 2, 0), "skipped waits on chunk mismatch");
    check(!su::must_wait_for_routing(true, 2, 0, 2, 0), "skipped proceeds when layer+chunk routed");
}

struct SimBatch {
    int k = 0, il = 0, j0 = 0, n = 0;
};

struct SimLayer {
    int il = 0;
    int n_slots = 0;
    std::vector<int> host_list;
    std::vector<float> expert_bias;  // deterministic per-expert value
};

struct SimChunkLayer {
    std::vector<int> bounds;  // size = n_slots + host_list.size() + 1
    std::vector<int> row_tok;
    std::vector<float> row_w;
};

struct SimResult {
    std::vector<float> acc;
    size_t copied = 0;
    size_t skipped = 0;
    std::vector<int> advised_experts;
    std::vector<int> read_experts;
};

// Simulate chunked prefill streamer (non-skipped vs skipped vs DS4_READAHEAD_PICKED=1)
// including ring slot reuse, virtual slot preservation, and exact accumulation order.
SimResult run_simulation(const std::vector<SimLayer>& layers,
                         const std::vector<std::vector<SimChunkLayer>>& cl_data,
                         const std::vector<int>& chunk_T,
                         int ring_parts,
                         int ring_n,
                         int sur,
                         bool ra_picked,
                         bool file_experts) {
    SimResult res;
    const int nk = (int) chunk_T.size();
    const int B = std::max(1, ring_n / ring_parts);

    std::vector<SimBatch> batches;
    for (int k = 0; k < nk; ++k)
        for (int il = 0; il < (int) layers.size(); ++il)
            for (int j0 = 0; j0 < (int) layers[il].host_list.size(); j0 += B)
                batches.push_back({k, il, j0, std::min(B, (int) layers[il].host_list.size() - j0)});

    const auto skip_k = su::make_skip_mask(chunk_T, sur);
    auto skips = [&](int k) { return k >= 0 && (size_t) k < skip_k.size() && skip_k[(size_t) k]; };

    // Ring slots hold sentinel NaN for uncopied experts to catch any accidental read!
    const float kPoison = std::nanf("1");
    std::vector<std::vector<float>> ring((size_t) ring_parts, std::vector<float>((size_t) B, kPoison));

    size_t cp = 0, kp = 0;
    std::atomic<size_t> done{0};
    int routed_layer = -1, routed_chunk = -1;
    std::vector<int> routed_bounds;

    std::vector<std::vector<int>> ra_pick;
    std::atomic<size_t> ra_routed{0};
    std::atomic<bool> ra_stop{false};
    std::atomic<bool> ra_done{false};
    if (ra_picked && file_experts) ra_pick.assign(batches.size(), {});

    auto ra_publish = [&](const SimLayer& L0, int k, const std::vector<int>& b) {
        if (ra_pick.empty()) return;
        size_t q = kp;
        while (q < batches.size() && !(batches[q].il == L0.il && batches[q].k == k)) ++q;
        if (q == batches.size()) return;
        for (; q < batches.size() && batches[q].il == L0.il && batches[q].k == k; ++q) {
            const SimBatch& bt = batches[q];
            su::collect_ra_picks(L0.n_slots, bt.j0, bt.n, L0.host_list, b, ra_pick[q]);
        }
        if (q > ra_routed.load(std::memory_order_relaxed)) ra_routed.store(q, std::memory_order_release);
    };

    std::thread ra;
    if (file_experts && !batches.empty()) {
        ra = std::thread([&] {
            for (size_t q = 0; q < batches.size() && !ra_stop.load(std::memory_order_relaxed);) {
                const SimBatch& bt = batches[q];
                const SimLayer& l0 = layers[(size_t) bt.il];
                const bool picked = !ra_pick.empty() && skips(bt.k);
                if (picked && ra_routed.load(std::memory_order_acquire) <= q) {
                    std::this_thread::yield();
                    continue;
                }
                if (picked) {
                    for (int e : ra_pick[q]) res.advised_experts.push_back(e);
                } else {
                    for (int i = 0; i < bt.n; ++i)
                        res.advised_experts.push_back(l0.host_list[(size_t) (bt.j0 + i)]);
                }
                ++q;
            }
            ra_done.store(true, std::memory_order_release);
        });
    }

    auto copy_ahead = [&] {
        while (cp < batches.size() && cp < kp + (size_t) ring_parts) {
            const SimBatch& bt = batches[cp];
            const bool sk = skips(bt.k);
            if (su::must_wait_for_routing(sk, bt.il, bt.k, routed_layer, routed_chunk)) break;
            const int half = (int) (cp % (size_t) ring_parts);
            const SimLayer& l0 = layers[(size_t) bt.il];
            // Poison the reused ring part first so stale values can never mask a missing copy.
            std::fill(ring[(size_t) half].begin(), ring[(size_t) half].end(), kPoison);
            for (int i = 0; i < bt.n; ++i) {
                const bool pk = su::batch_item_picked(sk, bt.il, bt.k, routed_layer, routed_chunk,
                                                      l0.n_slots, bt.j0, i, routed_bounds);
                if (!pk) {
                    ++res.skipped;
                    continue;
                }
                if (sk) ++res.copied;
                const int e = l0.host_list[(size_t) (bt.j0 + i)];
                ring[(size_t) half][(size_t) i] = l0.expert_bias[(size_t) e];
                res.read_experts.push_back(e);
            }
            ++cp;
            done.store(cp, std::memory_order_relaxed);
        }
    };

    copy_ahead();

    for (int k = 0; k < nk; ++k) {
        const int T = chunk_T[(size_t) k];
        for (int il = 0; il < (int) layers.size(); ++il) {
            const SimLayer& L0 = layers[(size_t) il];
            const SimChunkLayer& cl = cl_data[(size_t) k][(size_t) il];
            if (skips(k)) {
                routed_layer = L0.il;
                routed_chunk = k;
                routed_bounds = cl.bounds;
                ra_publish(L0, k, cl.bounds);
                copy_ahead();
            }

            std::vector<float> acc((size_t) T, 0.0f);
            int nb = 0;
            for (size_t q = kp; q < batches.size() && batches[q].il == L0.il && batches[q].k == k; ++q) ++nb;
            for (int bi = 0; bi < nb; ++bi) {
                const SimBatch& bt = batches[kp];
                const int half = (int) (kp % (size_t) ring_parts);
                const int v0 = L0.n_slots + bt.j0;
                for (int i = 0; i < bt.n; ++i) {
                    const int v = v0 + i;
                    const int a = cl.bounds[(size_t) v], b = cl.bounds[(size_t) v + 1];
                    if (b <= a) continue;
                    const float eval = ring[(size_t) half][(size_t) i];
                    check(!std::isnan(eval), "picked expert slot must never be poisoned/uncopied");
                    for (int r = a; r < b; ++r) {
                        const int tok = cl.row_tok[(size_t) r];
                        acc[(size_t) tok] += eval * cl.row_w[(size_t) r];
                    }
                }
                ++kp;
                copy_ahead();
            }
            for (float v : acc) res.acc.push_back(v);
        }
    }

    // Wait for read_ahead to drain all batches so assertions on advised_experts are deterministic.
    if (ra.joinable()) {
        while (!ra_done.load(std::memory_order_acquire)) std::this_thread::yield();
        ra_stop.store(true);
        ra.join();
    }
    return res;
}

void test_streamer_parity_and_readahead() {
    std::mt19937 rng(0xD541C0DEu);
    const std::vector<int> chunk_T = {16, 48, 32};  // mixed sizes to test partial skipping
    const int n_layers = 4;
    const int n_exp = 40;
    const int n_slots = 12;
    const int ring_parts = 4;
    const int ring_n = 16;  // B = 4

    std::vector<SimLayer> layers((size_t) n_layers);
    for (int il = 0; il < n_layers; ++il) {
        layers[(size_t) il].il = il;
        layers[(size_t) il].n_slots = n_slots;
        layers[(size_t) il].expert_bias.resize((size_t) n_exp);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        for (int e = 0; e < n_exp; ++e) {
            layers[(size_t) il].expert_bias[(size_t) e] = dist(rng);
            if (e >= n_slots) layers[(size_t) il].host_list.push_back(e);
        }
    }

    std::vector<std::vector<SimChunkLayer>> cl_data(chunk_T.size(), std::vector<SimChunkLayer>((size_t) n_layers));
    size_t total_streamed_slots = 0;
    size_t total_picked_streamed = 0;
    for (size_t k = 0; k < chunk_T.size(); ++k) {
        for (int il = 0; il < n_layers; ++il) {
            const int n_host = (int) layers[(size_t) il].host_list.size();
            const int n_vs = n_slots + n_host;
            SimChunkLayer& cl = cl_data[k][(size_t) il];
            cl.bounds.assign((size_t) n_vs + 1, 0);
            std::uniform_int_distribution<int> tok_dist(0, chunk_T[k] - 1);
            std::uniform_real_distribution<float> w_dist(0.1f, 1.5f);
            std::uniform_int_distribution<int> pick_dist(0, 4);  // ~20% active

            int pos = 0;
            for (int v = 0; v < n_vs; ++v) {
                cl.bounds[(size_t) v] = pos;
                int cnt = 0;
                // Force one all-empty batch (layer 1, chunk 0, j0=0..3) and one all-full batch (layer 2, chunk 0, j0=0..3).
                if (k == 0 && il == 1 && v >= n_slots && v < n_slots + 4) {
                    cnt = 0;
                } else if (k == 0 && il == 2 && v >= n_slots && v < n_slots + 4) {
                    cnt = 2;
                } else if (pick_dist(rng) == 0) {
                    cnt = 1 + (int) (rng() % 3);
                }
                for (int r = 0; r < cnt; ++r) {
                    cl.row_tok.push_back(tok_dist(rng));
                    cl.row_w.push_back(w_dist(rng));
                }
                pos += cnt;
                if (v >= n_slots) {
                    ++total_streamed_slots;
                    if (cnt > 0) ++total_picked_streamed;
                }
            }
            cl.bounds[(size_t) n_vs] = pos;
        }
    }

    const auto base = run_simulation(layers, cl_data, chunk_T, ring_parts, ring_n, /*sur=*/0, false, true);
    const auto skip_all = run_simulation(layers, cl_data, chunk_T, ring_parts, ring_n, /*sur=*/INT_MAX, false, true);
    const auto skip_ra = run_simulation(layers, cl_data, chunk_T, ring_parts, ring_n, /*sur=*/INT_MAX, true, true);
    const auto skip_partial = run_simulation(layers, cl_data, chunk_T, ring_parts, ring_n, /*sur=*/32, true, true);

    // Bit-exact float32 parity across every mode
    check(base.acc.size() == skip_all.acc.size(), "acc size matches (skip_all)");
    check(std::memcmp(base.acc.data(), skip_all.acc.data(), base.acc.size() * sizeof(float)) == 0,
          "bit-exact parity: non-skipped vs skip_all");
    check(std::memcmp(base.acc.data(), skip_ra.acc.data(), base.acc.size() * sizeof(float)) == 0,
          "bit-exact parity: non-skipped vs skip_all + READAHEAD_PICKED=1");
    check(std::memcmp(base.acc.data(), skip_partial.acc.data(), base.acc.size() * sizeof(float)) == 0,
          "bit-exact parity: non-skipped vs partial chunk threshold + READAHEAD_PICKED=1");

    // Transfer count invariants
    check(base.skipped == 0 && base.copied == 0, "base tracks 0 skipped/copied");
    check(base.read_experts.size() == total_streamed_slots, "base reads every streamed expert");
    check(base.advised_experts.size() == total_streamed_slots, "base advises every streamed expert");

    check(skip_all.copied == total_picked_streamed, "skip_all copies exact picked count");
    check(skip_all.skipped == total_streamed_slots - total_picked_streamed, "skip_all skips exact unpicked count");
    check(skip_all.read_experts.size() == total_picked_streamed, "skip_all reads only picked experts");
    check(skip_all.advised_experts.size() == total_streamed_slots, "skip_all without READAHEAD_PICKED advises all");

    check(skip_ra.read_experts == skip_ra.advised_experts, "READAHEAD_PICKED=1 advises exact same experts as copied");
    check(skip_ra.advised_experts.size() == total_picked_streamed, "READAHEAD_PICKED=1 skips advising unpicked experts");
    check(skip_ra.copied == skip_all.copied && skip_ra.skipped == skip_all.skipped, "skip counts identical with READAHEAD_PICKED=1");

    // Partial chunk threshold: chunks 0 (16) and 2 (32) skip; chunk 1 (48) reads whole
    check(skip_partial.copied + skip_partial.skipped > 0 && skip_partial.skipped < skip_all.skipped,
          "partial threshold skips only chunks <= sur");
    check(skip_partial.read_experts == skip_partial.advised_experts,
          "partial threshold + READAHEAD_PICKED=1 advises exact same experts as read");
}

}  // namespace

int main() {
    test_env_parsing();
    test_skip_mask_and_routing_wait();
    test_streamer_parity_and_readahead();
    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_skip_unpicked_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ds4_skip_unpicked_test: PASS\n");
    return 0;
}
