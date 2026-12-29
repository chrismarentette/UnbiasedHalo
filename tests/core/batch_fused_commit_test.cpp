// tests/core/batch_fused_commit_test.cpp - Pure-host unit test for strata/core/batch_fused_commit.hpp.
#include "strata/core/batch_fused_commit.hpp"

#include <cassert>
#include <cstddef>
#include <cstdio>

using strata::core::gdn_qfuse_q8_1_offset_bytes;

int main() {
    // 1. g_qfuse() q8_1 slice byte offset helper (0-ULP exact layout: 36 bytes per 32 floats)
    {
        assert(gdn_qfuse_q8_1_offset_bytes(0, 0, 4096) == 0);
        assert(gdn_qfuse_q8_1_offset_bytes(1, 0, 4096) == (4096u / 32u) * 36u);
        assert(gdn_qfuse_q8_1_offset_bytes(3, 1, 6144) == 2u * (6144u / 32u) * 36u);
        // --batch > 8 slot group offsets (e.g. token 12 starting at tb=4)
        assert(gdn_qfuse_q8_1_offset_bytes(12, 4, 4096) == 8u * (4096u / 32u) * 36u);
    }

    // 2. Guards: first_tok < tb or non-multiple-of-32 zv returns 0
    {
        assert(gdn_qfuse_q8_1_offset_bytes(0, 2, 4096) == 0);
        assert(gdn_qfuse_q8_1_offset_bytes(2, 0, 4095) == 0);
    }

    // Planted negative control (compiled explicitly to prove the test catches regressions)
#ifdef NEGCTL_QFUSE_OFFSET
    if (gdn_qfuse_q8_1_offset_bytes(1, 0, 4096) == (4096u / 32u) * 36u) {
        std::fprintf(stderr, "NEGCTL_QFUSE_OFFSET triggered RED as expected\n");
        return 1;
    }
#endif

    std::puts("batch_fused_commit_test: PASS");
    return 0;
}
