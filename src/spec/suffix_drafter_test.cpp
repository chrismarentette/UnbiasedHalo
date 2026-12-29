// src/spec/suffix_drafter_test.cpp - plan v0.3 P6: suffix-lookup drafter tests and an offline simulation.
//
//   suffix_drafter_test                      unit tests
//   suffix_drafter_test --simulate [--k K] FILE.ids ...
//
// The simulation replays text as if a model had produced it: each step drafts up to K tokens, accepts the
// prefix that matches the true next tokens, and commits that prefix plus one model token (the verify pass's
// bonus). tokens/step is the lookup drafter's ceiling speedup on that text when a K+1-token verify costs the same
// as a 1-token step. Two regimes per file:
//   continue  history = first half of the prompt; generate its second half (natural continuation)
//   copy      history = the whole prompt; generate its middle third again (output quoting input: edits)
// No model runs; this measures the drafter on text, not on the model's own outputs.
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using strata::spec::SuffixDrafter;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}

std::vector<int32_t> read_ids(const char* path) {
    std::ifstream f(path);
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    for (char& c : text) if (c == ',') c = ' ';
    std::istringstream in(text);
    std::vector<int32_t> ids;
    for (int32_t v; in >> v;) ids.push_back(v);
    return ids;
}

struct Sim { long steps = 0, tokens = 0, proposals = 0, accepted = 0; };

Sim simulate(const std::vector<int32_t>& history, const std::vector<int32_t>& target, int K) {
    SuffixDrafter d(3, 32, history.size() + target.size() + 16);
    d.append(history.data(), history.size());
    Sim s;
    std::vector<int32_t> draft(K);
    size_t i = 0;
    while (i < target.size()) {
        const int n = d.propose(K, draft.data());
        int a = 0;
        while (a < n && i + a < target.size() && draft[a] == target[i + a]) ++a;
        if (n > 0) { ++s.proposals; s.accepted += a; }
        const size_t commit = std::min(target.size() - i, (size_t) a + 1);
        d.append(&target[i], commit);
        i += commit;
        s.tokens += (long) commit;
        ++s.steps;
    }
    return s;
}

void unit_tests() {
    {   // a repeated passage is proposed verbatim
        SuffixDrafter d;
        const std::vector<int32_t> doc = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        d.append(doc.data(), doc.size());
        const int32_t again[] = {10, 11, 12};
        d.append(again, 3);
        int32_t out[8];
        const int n = d.propose(5, out);
        check(n == 5 && out[0] == 13 && out[4] == 17, "repeat proposes the continuation");
        check(d.last_match() == 3, "match length is the shared suffix");
    }
    {   // no earlier occurrence: nothing proposed
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 4, 5, 6, 7};
        d.append(doc.data(), doc.size());
        int32_t out[4];
        check(d.propose(4, out) == 0, "no match proposes nothing");
    }
    {   // two occurrences of the trigram: the longer match wins even though it is older
        SuffixDrafter d;
        const std::vector<int32_t> doc = {7, 8, 1, 2, 3, 100, 101, 9, 1, 2, 3, 200, 201, 50, 7, 8, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[2];
        const int n = d.propose(2, out);
        check(n == 2 && out[0] == 100 && out[1] == 101, "longest match preferred over most recent");
        check(d.last_match() == 5, "longest match length 5");
    }
    {   // a match shorter than min_match is ignored (only a bigram in common)
        SuffixDrafter d(4);
        const std::vector<int32_t> doc = {1, 2, 3, 9, 5, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[2];
        check(d.propose(2, out) == 0, "min_match respected");
    }
    {   // periodic text: the continuation may run into the current suffix
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 1, 2, 3, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[6];
        const int n = d.propose(6, out);
        check(n >= 3 && out[0] == 1 && out[1] == 2 && out[2] == 3, "periodic continuation");
    }
    {   // bounded memory: appending beyond the nominal capacity does not crash and still works
        SuffixDrafter d(3, 32, 1024);
        std::vector<int32_t> doc;
        for (int i = 0; i < 5000; ++i) doc.push_back(i % 997);
        d.append(doc.data(), doc.size());
        int32_t out[4];
        check(d.propose(4, out) > 0, "propose after overflow of nominal capacity");
    }
    {
        // --lookup-chain: the match continues from the drafts appended to the history, which stays unchanged
        SuffixDrafter d(3, 32, 256);
        const int32_t hist[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 51, 52, 1, 2};
        d.append(hist, sizeof(hist) / sizeof(hist[0]));
        const int32_t drafts[] = {3, 4};
        int32_t out[8] = {};
        const int k = d.propose_after(drafts, 2, 3, out);
        check(k == 3 && out[0] == 5 && out[1] == 6 && out[2] == 7, "propose_after continues after the drafts");
        check(d.last_match() >= 4, "propose_after match length counts the drafts");
        check(d.size() == sizeof(hist) / sizeof(hist[0]), "propose_after leaves the history unchanged");
        const int32_t miss[] = {99, 98, 97};
        check(d.propose_after(miss, 3, 3, out) == 0, "propose_after without a match proposes nothing");
        // the plain proposal is unaffected: the history's own suffix (52, 1, 2) has no earlier occurrence
        check(d.propose(3, out) == 0, "propose after propose_after");
        check(d.propose_after(nullptr, 0, 3, out) == d.propose(3, out), "propose_after with no drafts == propose");
    }
    std::printf("suffix_drafter unit tests: %s\n", g_fail ? "FAILED" : "OK");
}

// ---- EDIT CARRY (clean-room take on Infernix@9f77f2cf's concept; see the header) ----------------------
// The shapes below reuse one skeleton: the ORIGINAL block carries a longer shared context (so the exact
// match lands on it), a STRICTLY NEWER occurrence is the model's edited rewrite (one substituted run), and
// the current suffix replays the original's context. The proposal must stream from the EDITED copy.
void edit_carry_tests() {
    // helper: append a vector
    auto app = [](SuffixDrafter& d, const std::vector<int32_t>& v) { d.append(v.data(), v.size()); };
    {
        // the repeated rename carries: 99 was rewritten to 77 once; the next copy must propose 77, not 99
        SuffixDrafter d(3, 32, 4096);
        app(d, {7, 8, 5, 6, 5, 6, 7, 8, 99, 10, 11, 12, 13, 14});            // prompt block, token 99
        app(d, {3, 5, 6, 7, 8, 77, 10, 11, 12, 13, 14});                      // the edited rewrite: 99 -> 77
        app(d, {7, 8, 5, 6, 5, 6, 7, 8});                                     // the next site, before the edit
        int32_t out[8] = {};
        const int n = d.propose(6, out);
        check(n == 6 && out[0] == 77 && out[1] == 10 && out[5] == 14,
              "edit carry: the proposal streams from the EDITED copy (77), not the original (99)");
        check(d.last_match() == 4, "edit carry reports the edited copy's context length");
        // window bound: the proposal never exceeds max_k nor runs past the current suffix
        const int m = d.propose(2, out);
        check(m == 2 && out[0] == 77 && out[1] == 10, "edit carry respects max_k");
    }
    {
        // bounded window: an 12-for-12 substitution carries, a 13-for-13 one does NOT (Infernix's bound)
        const auto build = [](int run_len) {
            std::vector<int32_t> seq = {7, 8, 5, 6, 5, 6, 7, 8};
            for (int i = 0; i < run_len; ++i) seq.push_back(200 + i);         // the ORIGINAL run E
            seq.insert(seq.end(), {900, 901, 902, 903});
            seq.push_back(3);
            seq.insert(seq.end(), {5, 6, 7, 8});
            for (int i = 0; i < run_len; ++i) seq.push_back(400 + i);         // the EDITED run R
            seq.insert(seq.end(), {900, 901, 902, 903});
            seq.insert(seq.end(), {7, 8, 5, 6, 5, 6, 7, 8});                  // the next site
            return seq;
        };
        SuffixDrafter d12(3, 32, 4096);
        const std::vector<int32_t> s12 = build(12);
        d12.append(s12.data(), s12.size());
        int32_t out[4] = {};
        check(d12.propose(4, out) >= 1 && out[0] == 400, "a 12-for-12 substitution carries into the copy");
        SuffixDrafter d13(3, 32, 4096);
        const std::vector<int32_t> s13 = build(13);
        d13.append(s13.data(), s13.size());
        check(d13.propose(4, out) >= 1 && out[0] == 200, "a 13-for-13 divergence is NOT carried (window)");
    }
    {
        // a newer copy whose continuation simply DIVERGES (no re-alignment) is not an edit: the exact
        // proposal from the original stands, token for token
        SuffixDrafter d(3, 32, 4096);
        app(d, {7, 8, 5, 6, 5, 6, 7, 8, 99, 10, 11, 12, 13, 14});
        app(d, {3, 5, 6, 7, 8, 77, 80, 81, 82, 83, 84});                      // different tail, no re-align
        app(d, {7, 8, 5, 6, 5, 6, 7, 8});
        int32_t out[8] = {};
        const int n = d.propose(6, out);
        check(n >= 1 && out[0] == 99 && out[1] == 10, "a diverging (non-realigning) copy is not carried");
    }
    {
        // no regression: a verbatim repeat still proposes its exact continuation (no edit anywhere)
        SuffixDrafter d(3, 32, 4096);
        app(d, {7, 8, 5, 6, 7, 8, 21, 22, 23, 24});
        app(d, {4, 5, 6, 7, 8, 21, 22, 23, 24});                              // copied, not edited
        app(d, {7, 8, 5, 6, 7, 8});
        int32_t out[8] = {};
        const int n = d.propose(4, out);
        check(n == 4 && out[0] == 21 && out[1] == 22 && out[2] == 23 && out[3] == 24,
              "exact copies are untouched by the carry pass");
    }
    {
        // every carried proposal token is a real history token (no invented ids), and the proposal stays
        // within [1, max_k]; repeated proposes are stable (the drafter is pure until append)
        SuffixDrafter d(3, 32, 4096);
        app(d, {7, 8, 5, 6, 5, 6, 7, 8, 99, 10, 11, 12, 13, 14, 3, 5, 6, 7, 8, 77, 10, 11, 12, 13, 14,
                7, 8, 5, 6, 5, 6, 7, 8});
        int32_t a[6], b[6];
        const int na = d.propose(6, a), nb = d.propose(6, b);
        check(na == nb && std::equal(a, a + na, b), "propose is pure and repeatable");
        const auto& h = d.history();
        bool all_real = na > 0;
        for (int i = 0; i < na; ++i) all_real = all_real && std::find(h.begin(), h.end(), a[i]) != h.end();
        check(all_real, "carried tokens are all real history tokens");
    }
    std::printf("suffix_drafter edit-carry tests: %s\n", g_fail ? "FAILED" : "OK");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--simulate") == 0) {
        int K = 8, first = 2;
        if (argc > 3 && std::strcmp(argv[2], "--k") == 0) { K = std::atoi(argv[3]); first = 4; }
        std::printf("%-28s %8s | %-44s | %-44s\n", "prompt", "tokens", "continue: tok/step  proposals  acc/proposal",
                    "copy: tok/step  proposals  acc/proposal");
        for (int f = first; f < argc; ++f) {
            const std::vector<int32_t> ids = read_ids(argv[f]);
            if (ids.size() < 64) continue;
            const size_t half = ids.size() / 2;
            const Sim c = simulate({ids.begin(), ids.begin() + half}, {ids.begin() + half, ids.end()}, K);
            const size_t a = ids.size() / 3, b = 2 * ids.size() / 3;
            const Sim p = simulate(ids, {ids.begin() + a, ids.begin() + b}, K);
            const char* name = std::strrchr(argv[f], '/') ? std::strrchr(argv[f], '/') + 1 : argv[f];
            std::printf("%-28s %8zu | %8.2f %10.1f%% %10.2f              | %8.2f %10.1f%% %10.2f\n", name, ids.size(),
                        (double) c.tokens / c.steps, 100.0 * c.proposals / c.steps,
                        c.proposals ? (double) c.accepted / c.proposals : 0.0, (double) p.tokens / p.steps,
                        100.0 * p.proposals / p.steps, p.proposals ? (double) p.accepted / p.proposals : 0.0);
        }
        return 0;
    }
    unit_tests();
    edit_carry_tests();
    return g_fail ? 1 : 0;
}
