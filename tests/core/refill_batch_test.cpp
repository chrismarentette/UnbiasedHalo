// tests/core/refill_batch_test.cpp - host-only unit test for batched refill pair collection/dedupe/ordering (c18d7c / 1b).
#include "strata/core/refill_batch.hpp"

#include <cstdio>
#include <utility>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg));                   \
            ++g_fail;                                                                      \
        }                                                                                  \
    } while (0)

using strata::core::refill_batch::collect_refill_pairs;
using strata::core::refill_batch::kRefillBatchSize;
using strata::core::refill_batch::order_refill_batches;

}  // namespace

int main() {
    // 1: empty input
    {
        std::vector<std::pair<int32_t, int32_t>> lent;
        CHECK(collect_refill_pairs(lent, 8).empty(), "empty lent produces empty pairs");
    }
    // 2: invalid n_expert
    {
        std::vector<std::pair<int32_t, int32_t>> lent = {{1, 0}};
        CHECK(collect_refill_pairs(lent, 0).empty(), "n_expert=0 produces empty pairs");
    }
    // 3: dedupe & deterministic (layer, expert) sort
    {
        std::vector<std::pair<int32_t, int32_t>> lent = {
            {17, 0},  // (2, 1)
            {5, 1},   // (0, 5)
            {17, 2},  // duplicate (2, 1)
            {8, 3},   // (1, 0)
            {-1, 4},  // ignored negative index
            {5, 5},   // duplicate (0, 5)
        };
        const auto pairs = collect_refill_pairs(lent, 8);
        CHECK(pairs.size() == 3, "duplicates and negatives removed");
        CHECK(pairs.size() == 3 && pairs[0] == std::make_pair(0, 5), "pairs[0] == (0,5)");
        CHECK(pairs.size() == 3 && pairs[1] == std::make_pair(1, 0), "pairs[1] == (1,0)");
        CHECK(pairs.size() == 3 && pairs[2] == std::make_pair(2, 1), "pairs[2] == (2,1)");
    }
    // 4: file-read ordering permutation applied
    {
        std::vector<std::pair<int32_t, int32_t>> pairs = {{0, 1}, {1, 2}, {2, 3}};
        std::vector<int64_t> order = {2, 0, 1};
        const auto batches = order_refill_batches(pairs, order, 64);
        CHECK(batches.size() == 1, "single batch for 3 pairs");
        CHECK(batches[0].size() == 3, "3 items in batch");
        CHECK(batches[0][0] == std::make_pair(2, 3), "order[0]=2 applied");
        CHECK(batches[0][1] == std::make_pair(0, 1), "order[1]=0 applied");
        CHECK(batches[0][2] == std::make_pair(1, 2), "order[2]=1 applied");
    }
    // 5: 64-item chunking
    {
        std::vector<std::pair<int32_t, int32_t>> pairs;
        std::vector<int64_t> order;
        for (int32_t i = 0; i < 130; ++i) {
            pairs.emplace_back(i / 16, i % 16);
            order.push_back(129 - i);
        }
        const auto batches = order_refill_batches(pairs, order, kRefillBatchSize);
        CHECK(batches.size() == 3, "130 items split into 3 batches (64,64,2)");
        CHECK(batches[0].size() == 64, "batch 0 has 64");
        CHECK(batches[1].size() == 64, "batch 1 has 64");
        CHECK(batches[2].size() == 2, "batch 2 has 2");
        CHECK(batches[0][0] == pairs[129], "reverse order preserved in batch 0");
    }

    std::printf("refill_batch_test: %s (failures=%d)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
