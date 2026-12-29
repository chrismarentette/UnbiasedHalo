// tests/core/sampler_topk_test.cpp - bit-exact parity of the direct-logit top-k extraction (sampler_topk.hpp)
// against a REFERENCE that sorts the whole vocabulary, plus the deterministic-tie sampler-chain parity the
// upstream fix (llama.cpp@fd36a77c) promises: T=0 greedy exact, T>0 seeded draws exact.  CPU only.
#include "strata/core/sampler_topk.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

using strata::core::TopKPick;
using strata::core::top_k_extract;
using strata::core::topk_before;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}

const float kInf = std::numeric_limits<float>::infinity();
const float kNaN = std::numeric_limits<float>::quiet_NaN();

// The reference: sort EVERY id of the vocabulary, canonically. This is what the old host samplers paid for
// (a full-vocab allocation and sort every token); the extraction must equal its head, element for element.
std::vector<TopKPick> reference_full_sort(const std::vector<float>& lg) {
    std::vector<TopKPick> all(lg.size());
    for (size_t i = 0; i < lg.size(); ++i) all[i] = TopKPick{lg[i], (int32_t)i};
    std::sort(all.begin(), all.end(), topk_before);
    return all;
}

bool same(const std::vector<TopKPick>& a, const std::vector<TopKPick>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].id != b[i].id) return false;
        if (a[i].logit != b[i].logit && !(std::isnan(a[i].logit) && std::isnan(b[i].logit))) return false;
    }
    return true;
}

void parity_against_reference(const std::vector<float>& lg, const char* what) {
    const std::vector<TopKPick> full = reference_full_sort(lg);
    const int ks[] = {1, 5, 40, (int)lg.size(), (int)lg.size() / 2 + 1, 300};  // incl. k = n_vocab and > window
    for (const int k : ks) {
        if (k <= 0) continue;
        std::vector<TopKPick> got((size_t)k);
        const int m = top_k_extract(lg.data(), (int)lg.size(), k, got.data());
        got.resize((size_t)m);
        const size_t want = (size_t)(k < (int)lg.size() ? k : (int)lg.size());
        check(same(got, std::vector<TopKPick>(full.begin(), full.begin() + (ptrdiff_t)want)),
              what);
    }
}

// The sampler chain both paths run inside, as in the host samplers: softmax over the top-k at T, cumulative
// draw.  Bit-exact means the SAME id for the SAME rng state, so the tie ORDER is part of what is compared.
int sample_from(const std::vector<TopKPick>& top, float temperature, std::mt19937_64& rng) {
    std::vector<double> p(top.size());
    double mx = top[0].logit, sum = 0;
    for (size_t i = 1; i < top.size(); ++i) mx = std::max(mx, (double)top[i].logit);
    for (size_t i = 0; i < top.size(); ++i) sum += (p[i] = std::exp(((double)top[i].logit - mx) / temperature));
    std::uniform_real_distribution<double> u(0.0, sum);
    double r = u(rng);
    for (size_t i = 0; i < top.size(); ++i)
        if ((r -= p[i]) <= 0) return top[i].id;
    return top.back().id;
}

void test_random_parity() {
    std::mt19937_64 rng(20261228ull);
    std::uniform_real_distribution<float> uni(-30.f, 30.f);
    // small vocabs with forced ties: 16 slots drawn from 5 distinct values tie constantly
    for (int round = 0; round < 200; ++round) {
        std::vector<float> lg(16);
        for (float& v : lg) v = (float)((int)(uni(rng) * 4)) / 4.f;   // quantized -> many exact ties
        parity_against_reference(lg, "quantized ties parity");
    }
    // mid vocabs, continuous, occasional duplicates and ±inf / NaN sprinkles
    for (int round = 0; round < 40; ++round) {
        std::vector<float> lg(5000);
        for (float& v : lg) v = uni(rng);
        for (int t = 0; t < 60; ++t) lg[(size_t)t] = 12.5f;            // a big tie block
        if (round % 5 == 0) lg[(size_t)(rng() % 5000)] = kInf;
        if (round % 7 == 0) lg[(size_t)(rng() % 5000)] = -kInf;
        if (round % 11 == 0) lg[(size_t)(rng() % 5000)] = kNaN;
        parity_against_reference(lg, "mid-vocab ties/inf/NaN parity");
    }
    // seeded T>0 draw parity: reference chain vs extracted chain, same rng, same id every draw
    std::vector<float> lg(20000);
    for (float& v : lg) v = (float)((int)(uni(rng) * 8)) / 8.f;
    const std::vector<TopKPick> full = reference_full_sort(lg);
    for (const int k : {1, 5, 40}) {
        std::vector<TopKPick> top((size_t)k);
        top_k_extract(lg.data(), (int)lg.size(), k, top.data());
        std::mt19937_64 r1(99), r2(99);
        for (int draw = 0; draw < 500; ++draw) {
            const int a = sample_from(std::vector<TopKPick>(full.begin(), full.begin() + k), 1.0f, r1);
            const int b = sample_from(std::vector<TopKPick>(top.begin(), top.end()), 1.0f, r2);
            check(a == b, "seeded T=1 draw parity");
        }
    }
}

void test_greedy_and_edges() {
    // T=0 greedy: the head of the extraction == std::max_element's first maximum (lowest tied id), even
    // when the ties are at the very top and even when the vocabulary is all-NaN (deterministic, no crash).
    {
        std::vector<float> lg = {1.f, 7.f, 3.f, 7.f, 7.f};
        std::vector<TopKPick> top(1);
        top_k_extract(lg.data(), (int)lg.size(), 1, top.data());
        check(top[0].id == 1, "greedy tie picks the lowest id, bit-exact with max_element");
        check(std::max_element(lg.begin(), lg.end()) - lg.begin() == 1, "max_element agrees");
    }
    {
        std::vector<float> lg(64, kNaN);
        std::vector<TopKPick> top(4);
        const int m = top_k_extract(lg.data(), (int)lg.size(), 4, top.data());
        check(m == 4 && top[0].id == 0 && std::isnan(top[0].logit), "all-NaN vocab is ranked deterministically");
    }
    {
        std::vector<float> lg = {kNaN, 5.f, kInf, 5.f, kNaN};
        std::vector<TopKPick> top(5);
        top_k_extract(lg.data(), (int)lg.size(), 5, top.data());
        check(top[0].id == 2 && top[1].id == 1 && top[2].id == 3 && top[3].id == 0 && top[4].id == 4,
              "+Inf first, finite next, NaNs last in id order");
    }
    {
        // B5: NaN must NEVER beat -inf, even when NaN has a lower token index
        std::vector<float> lg = {kNaN, -kInf, 0.0f};
        std::vector<TopKPick> top2(2);
        const int m2 = top_k_extract(lg.data(), (int)lg.size(), 2, top2.data());
        check(m2 == 2 && top2[0].id == 2 && top2[1].id == 1 && top2[1].logit == -kInf,
              "{NaN, -inf, 0.0f} top_k=2 picks {2 (0.0f), 1 (-inf)}, never NaN");
        std::vector<float> lg2 = {kNaN, -kInf};
        std::vector<TopKPick> top1(1);
        const int m1 = top_k_extract(lg2.data(), (int)lg2.size(), 1, top1.data());
        check(m1 == 1 && top1[0].id == 1 && top1[0].logit == -kInf,
              "{NaN, -inf} top_k=1 picks 1 (-inf), never NaN");
        parity_against_reference(lg, "{NaN, -inf, 0.0f} full parity");
        parity_against_reference(lg2, "{NaN, -inf} full parity");
    }
    // edges: k = n_vocab is a full sort; empty and null inputs pick nothing; k <= 0 picks nothing
    {
        std::vector<float> lg = {2.f, 9.f, 2.f};
        std::vector<TopKPick> top(3);
        check(top_k_extract(lg.data(), 3, 3, top.data()) == 3 && top[0].id == 1 && top[1].id == 0 &&
                  top[2].id == 2, "k = n_vocab full sort with tie order 0 before 2");
        check(top_k_extract(nullptr, 10, 4, top.data()) == 0, "null logits picks nothing");
        std::vector<TopKPick> empty_out;
        check(top_k_extract(lg.data(), 0, 4, empty_out.data()) == 0, "empty vocab picks nothing");
        check(top_k_extract(lg.data(), 3, 0, top.data()) == 0, "k = 0 picks nothing");
    }
    // a strictly descending vocab (worst case for the insertion window) still equals the full sort
    {
        std::vector<float> lg(4096);
        for (size_t i = 0; i < lg.size(); ++i) lg[i] = (float)(lg.size() - i);
        parity_against_reference(lg, "descending vocab parity");
    }
}
}  // namespace

int main() {
    test_random_parity();
    test_greedy_and_edges();
    std::printf("sampler_topk_test: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
