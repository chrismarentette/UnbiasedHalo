// src/spec/draft_source_test.cpp - propose_from_sources: stack/heap buffer, empty/miss paths, and priority.
#include "strata/spec/draft_source.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <new>

using strata::spec::DraftSource;
using strata::spec::extra_draft_sources;
using strata::spec::propose_from_sources;

namespace {
bool g_count_alloc = false;
size_t g_allocs = 0;
}  // namespace

void* operator new(std::size_t n) {
    if (g_count_alloc) ++g_allocs;
    void* p = std::malloc(n == 0 ? 1 : n);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { operator delete(p); }

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

class StubSource final : public DraftSource {
public:
    StubSource(const char* name, int match, int ret_k, int base_tok)
        : name_(name), match_(match), ret_k_(ret_k), base_tok_(base_tok) {}
    const char* name() const override { return name_; }
    int propose(const int32_t*, int, int, int max_k, int32_t* out, int* match) override {
        const int n = ret_k_ < max_k ? ret_k_ : max_k;
        for (int i = 0; i < n; ++i) out[i] = base_tok_ + i;
        *match = match_;
        return ret_k_;
    }

private:
    const char* name_;
    int match_;
    int ret_k_;
    int base_tok_;
};
}  // namespace

int main() {
    std::printf("draft_source_test\n");
    extra_draft_sources().clear();

    // 1. max_k <= 0: returns 0 without touching out.
    {
        StubSource own("own", 10, 4, 100);
        int32_t out[4] = {-1, -1, -1, -1};
        int m = 99, src = 99;
        const int k = propose_from_sources(own, nullptr, 0, 0, 0, 3, out, &m, &src);
        check(k == 0 && m == 0 && src == -1 && out[0] == -1, "max_k <= 0 returns 0 and leaves out untouched");
    }

    // 2. Empty extra sources, own misses (k == 0 or match < min_match): zero heap allocs, out untouched.
    {
        StubSource miss("miss", 2, 3, 100);
        int32_t out[8] = {-7, -7, -7, -7, -7, -7, -7, -7};
        int m = 0, src = 0;
        g_allocs = 0;
        g_count_alloc = true;
        const int k = propose_from_sources(miss, nullptr, 0, 0, 8, 3, out, &m, &src);
        g_count_alloc = false;
        check(k == 0 && m == 0 && src == -1 && out[0] == -7, "below min_match rejected and leaves out untouched");
        check(g_allocs == 0, "small max_k (8) with no hit performs zero heap allocations");
    }

    // 3. Exact stack buffer boundary (max_k == 32): exact values and zero heap allocs.
    {
        StubSource own("own", 12, 40, 1000);  // returns k > max_k to test clamp
        int32_t out[32] = {};
        int m = 0, src = -1;
        g_allocs = 0;
        g_count_alloc = true;
        const int k = propose_from_sources(own, nullptr, 0, 0, 32, 3, out, &m, &src);
        g_count_alloc = false;
        bool vals_ok = (k == 32 && m == 12 && src == 0);
        for (int i = 0; i < 32 && vals_ok; ++i) vals_ok = (out[i] == 1000 + i);
        check(vals_ok, "max_k == 32 clamps and copies exact tokens");
        check(g_allocs == 0, "max_k == 32 performs zero heap allocations");
    }

    // 4. Large max_k (> 32): heap fallback preserves exact behavior and allocates.
    {
        StubSource own("own", 15, 50, 2000);
        int32_t out[48] = {};
        int m = 0, src = -1;
        g_allocs = 0;
        g_count_alloc = true;
        const int k = propose_from_sources(own, nullptr, 0, 0, 48, 3, out, &m, &src);
        g_count_alloc = false;
        bool vals_ok = (k == 48 && m == 15 && src == 0);
        for (int i = 0; i < 48 && vals_ok; ++i) vals_ok = (out[i] == 2000 + i);
        check(vals_ok, "max_k == 48 heap fallback clamps and copies exact tokens");
        check(g_allocs > 0, "max_k == 48 uses heap fallback buffer");
    }

    // 5. Multi-source priority: longer match wins, ties keep earlier source, null entries skipped.
    {
        StubSource own("own", 6, 4, 10);
        extra_draft_sources().push_back(nullptr);
        extra_draft_sources().push_back(std::make_unique<StubSource>("tie", 6, 4, 20));
        extra_draft_sources().push_back(std::make_unique<StubSource>("best", 10, 3, 30));
        extra_draft_sources().push_back(std::make_unique<StubSource>("tie_best", 10, 4, 40));
        int32_t out[4] = {};
        int m = 0, src = -1;
        g_allocs = 0;
        g_count_alloc = true;
        const int k = propose_from_sources(own, nullptr, 0, 0, 4, 3, out, &m, &src);
        g_count_alloc = false;
        // Null skipped: index 0 = own, 1 = tie, 2 = best, 3 = tie_best.
        check(k == 3 && m == 10 && src == 2 && out[0] == 30 && out[2] == 32,
              "longest match wins, ties keep earlier, null sources skipped");
        check(g_allocs == 0, "multi-source small max_k performs zero heap allocations");
        extra_draft_sources().clear();
    }

    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
