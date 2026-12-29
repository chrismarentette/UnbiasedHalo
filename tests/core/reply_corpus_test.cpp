// tests/core/reply_corpus_test.cpp
// Pure-host unit test for strata::spec::ReplyCorpus (28378e, MIT port of bpx03/QEngine@6292efc45).
#include "strata/spec/reply_corpus.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using strata::spec::ReplyCorpus;

namespace {

int failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++failures;
    }
}

void test_cross_turn_recall() {
    ReplyCorpus corpus;
    const std::vector<int32_t> turn1 = {10, 20, 30, 40, 50, 60, 70, 80};
    corpus.append(turn1.data(), turn1.size());
    corpus.end_turn();

    // Exact 4-token suffix match from a new turn recalls continuation {50, 60, 70, 80}
    const int32_t query4[] = {10, 20, 30, 40};
    int32_t out[8] = {};
    int match_len = 0;
    int k = corpus.propose(query4, 4, 8, out, &match_len);
    check(k == 4, "cross-turn n=4 recall returns 4 tokens");
    check(match_len == 4, "cross-turn n=4 match_len == 4");
    check(out[0] == 50 && out[1] == 60 && out[2] == 70 && out[3] == 80, "cross-turn continuation matches");

    // 6-token suffix match prefers longer match up to kMaxMatch (6)
    const int32_t query6[] = {10, 20, 30, 40, 50, 60};
    k = corpus.propose(query6, 6, 4, out, &match_len);
    check(k == 2, "cross-turn n=6 recall returns 2 tokens");
    check(match_len == 6, "cross-turn n=6 match_len == 6");
    check(out[0] == 70 && out[1] == 80, "cross-turn n=6 continuation matches");

    // Most-recent tie break: append a second turn with same 4-token prefix but different continuation
    const std::vector<int32_t> turn2 = {10, 20, 30, 40, 99, 100, 101};
    corpus.append(turn2.data(), turn2.size());
    corpus.end_turn();

    k = corpus.propose(query4, 4, 4, out, &match_len);
    check(k == 3, "most-recent tie returns 3 tokens");
    check(out[0] == 99 && out[1] == 100 && out[2] == 101, "most-recent tie wins");
}

void test_turn_boundary_isolation() {
    ReplyCorpus corpus;
    const int32_t t1[] = {1, 2, 3, 4, 5};
    const int32_t t2[] = {6, 7, 8, 9, 10};
    corpus.append(t1, 5);
#ifndef NEGCTL_BROKEN_SENTINEL
    corpus.end_turn();
#endif
    corpus.append(t2, 5);
    corpus.end_turn();

    // Query spanning the boundary {3, 4, 5, 6} MUST NOT match when end_turn() sentinel is present.
    const int32_t cross_q[] = {3, 4, 5, 6};
    int32_t out[4] = {};
    int match_len = 0;
    const int k = corpus.propose(cross_q, 4, 4, out, &match_len);
    check(k == 0 && match_len == 0, "sentinel blocks cross-turn match");

    // Continuation at end of t1 MUST stop at sentinel and not bleed into t2.
    const int32_t t1_prefix[] = {1, 2, 3, 4};
    const int k2 = corpus.propose(t1_prefix, 4, 4, out, &match_len);
    check(k2 == 1 && out[0] == 5, "continuation stops at turn-boundary sentinel");
}

void test_wrap_around() {
    ReplyCorpus corpus;
    const int32_t old_seq[] = {4242, 4243, 4244, 4245, 4246, 4247};
    corpus.append(old_seq, 6);
    corpus.end_turn();

    // Fill strictly past kCapacity (1,048,576 tokens) so old_seq is overwritten in the ring.
    const size_t fill_n = ReplyCorpus::kCapacity + 16;
    std::vector<int32_t> filler(4096);
    for (size_t done = 0; done < fill_n; done += filler.size()) {
        const size_t chunk = std::min(filler.size(), fill_n - done);
        for (size_t i = 0; i < chunk; ++i) {
            filler[i] = static_cast<int32_t>(100000 + ((done + i) & 0x7fff));
        }
        corpus.append(filler.data(), chunk);
    }
    corpus.end_turn();

    // Old evicted sequence must NOT match.
    const int32_t old_q[] = {4242, 4243, 4244, 4245};
    int32_t out[4] = {};
    int match_len = 0;
    const int k_old = corpus.propose(old_q, 4, 4, out, &match_len);
#ifdef NEGCTL_EXPECT_STALE_HIT
    check(k_old > 0, "planted negative control: expecting stale hit after wrap");
#else
    check(k_old == 0 && match_len == 0, "evicted pre-wrap sequence does not match");
#endif

    // Fresh sequence appended after wrap MUST match cleanly.
    const int32_t new_seq[] = {7001, 7002, 7003, 7004, 7005, 7006};
    corpus.append(new_seq, 6);
    corpus.end_turn();

    const int32_t new_q[] = {7001, 7002, 7003, 7004};
    const int k_new = corpus.propose(new_q, 4, 4, out, &match_len);
    check(k_new == 2 && out[0] == 7005 && out[1] == 7006, "post-wrap sequence matches cleanly");
}

void test_negative_and_oob_inputs() {
    ReplyCorpus corpus;
    const int32_t valid[] = {11, 22, 33, 44, 55};
    corpus.append(valid, 5);
    corpus.append(-5);  // negative treated as sentinel

    int32_t out[4] = {};
    int match_len = 99;
    check(corpus.propose(nullptr, 4, 4, out, &match_len) == 0 && match_len == 0, "null query rejected");
    check(corpus.propose(valid, 4, 4, nullptr, &match_len) == 0 && match_len == 0, "null out rejected");
    check(corpus.propose(valid, 4, 0, out, &match_len) == 0 && match_len == 0, "max_k == 0 rejected");
    check(corpus.propose(valid, 4, -2, out, &match_len) == 0 && match_len == 0, "max_k < 0 rejected");
    check(corpus.propose(valid, 3, 4, out, &match_len) == 0 && match_len == 0, "short query < 4 rejected");

    const int32_t neg_q[] = {11, 22, -1, 44};
    check(corpus.propose(neg_q, 4, 4, out, &match_len) == 0 && match_len == 0, "negative token in query rejected");

    corpus.reset();
    check(corpus.total_appended() == 0, "reset zeroes head");
    check(corpus.propose(valid, 4, 4, out, &match_len) == 0, "reset clears corpus");
}

void test_no_self_shadowing_or_sentinel_shadowing() {
    ReplyCorpus corpus;
    const int32_t prior_turn[] = {10, 20, 30, 40, 50, 60, 70, 80};
    corpus.append(prior_turn, 8);
    corpus.end_turn();

    // Multi-token active current turn (no end_turn() yet) matching prior_turn's prefix
    // MUST NOT shadow prior_turn.
    const int32_t active_turn[] = {10, 20, 30, 40};
    corpus.append(active_turn, 4);
    int32_t out[8] = {};
    int match_len = 0;
    int k = corpus.propose(active_turn, 4, 4, out, &match_len);
    check(k == 4 && match_len == 4 && out[0] == 50 && out[1] == 60 && out[2] == 70 && out[3] == 80,
          "active current turn does not shadow prior turn");

    // Ending that turn right after the 4-token prefix (sentinel-ended turn)
    // MUST NOT shadow prior_turn either.
    corpus.end_turn();
    k = corpus.propose(active_turn, 4, 4, out, &match_len);
    check(k == 4 && match_len == 4 && out[0] == 50 && out[1] == 60 && out[2] == 70 && out[3] == 80,
          "sentinel-ended turn does not shadow prior turn");
}

}  // namespace

int main() {
    test_cross_turn_recall();
    test_turn_boundary_isolation();
    test_wrap_around();
    test_negative_and_oob_inputs();
    test_no_self_shadowing_or_sentinel_shadowing();

    if (failures > 0) {
        std::fprintf(stderr, "reply_corpus_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("reply_corpus_test: ALL PASS\n");
    return 0;
}
