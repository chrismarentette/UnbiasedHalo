// src/spec/draft_source_test.cpp - propose_from_sources: stack/heap buffer, empty/miss paths, priority, caps, telemetry, adapters.
#include "strata/spec/draft_adapters.hpp"
#include "strata/spec/draft_source.hpp"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

using strata::spec::DFly2Adapter;
using strata::spec::DraftCaps;
using strata::spec::DraftResult;
using strata::spec::DraftSource;
using strata::spec::DSparkAdapter;
using strata::spec::MtpAdapter;
using strata::spec::PromptLookupSource;
using strata::spec::SpecTelemetry;
using strata::spec::SuffixDrafter;
using strata::spec::extra_draft_sources;
using strata::spec::propose_from_sources;

// TSan runtime owns global operator new/delete; detect both GCC (__SANITIZE_THREAD__) and Clang (__has_feature).
#if defined(__SANITIZE_THREAD__)
#define DST_TSAN_BUILD 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define DST_TSAN_BUILD 1
#endif
#endif

namespace {
bool g_count_alloc = false;
size_t g_allocs = 0;
}  // namespace

#if !defined(DST_TSAN_BUILD)
// Under TSan the sanitizer runtime owns the global operator new/delete definition, so keep the allocation
// counter hook only in non-TSan builds (and skip the positive alloc-count assertion below under TSan).
void* operator new(std::size_t n) {
    if (g_count_alloc) ++g_allocs;
    void* p = std::malloc(n == 0 ? 1 : n);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { operator delete(p); }
#endif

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
#if defined(DST_TSAN_BUILD)
        check(true, "max_k == 48 uses heap fallback buffer (allocator owned by TSan runtime)");
#else
        check(g_allocs > 0, "max_k == 48 uses heap fallback buffer");
#endif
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

    // 6. DraftCaps defaults and PromptLookupSource caps/propose.
    {
        StubSource stub("stub", 4, 2, 1);
        const DraftCaps dc = stub.caps();
        check(dc.max_k == 0 && !dc.supports_chain && !dc.supports_confidence && !dc.supports_tree && !dc.supports_slots,
              "DraftSource default caps are all zero/false");

        SuffixDrafter sd;
        PromptLookupSource pls(sd);
        const DraftCaps pc = pls.caps();
        check(pc.supports_chain && pc.supports_confidence && !pc.supports_tree && !pc.supports_slots,
              "PromptLookupSource advertises chain+confidence caps");
        const int32_t prompt[] = {1, 2, 3, 4, 5, 6, 7};
        pls.append(prompt, 7);
        const int32_t tail[] = {2, 3, 4};
        int32_t out[4] = {};
        int m = 0;
        const int k = pls.propose(tail, 3, 3, 4, out, &m);
        check(k > 0 && m >= 2 && out[0] == 5, "PromptLookupSource proposes expected continuation");
    }

    // 7. DraftResult overload and SpecTelemetry (including negative controls).
    {
        StubSource miss("miss", 1, 3, 100);
        StubSource hit("hit", 5, 3, 200);
        extra_draft_sources().push_back(std::make_unique<StubSource>("extra", 8, 4, 300));

        SpecTelemetry tel;
        int32_t out[4] = {-9, -9, -9, -9};

        // Negative control: max_k <= 0
        const DraftResult r0 = propose_from_sources(hit, nullptr, 0, 0, 0, 3, out, &tel);
        check(r0.count == 0 && r0.tokens == nullptr && r0.source_index == -1 && r0.source_name == nullptr &&
                  out[0] == -9,
              "negctl: DraftResult max_k <= 0 returns empty and leaves out untouched");

        // Negative control: miss below min_match (with empty extra sources)
        auto saved = std::move(extra_draft_sources());
        extra_draft_sources().clear();
        const DraftResult r_miss = propose_from_sources(miss, nullptr, 0, 0, 4, 3, out, &tel);
        check(r_miss.count == 0 && r_miss.match == 0 && r_miss.source_index == -1 && r_miss.source_name == nullptr,
              "negctl: DraftResult below min_match is empty");
        extra_draft_sources() = std::move(saved);

        // Hit from extra source
        const DraftResult r_hit = propose_from_sources(hit, nullptr, 0, 0, 4, 3, out, &tel);
        check(r_hit.count == 4 && r_hit.match == 8 && r_hit.source_index == 1 && r_hit.tokens == out &&
                  r_hit.source_name != nullptr && std::strcmp(r_hit.source_name, "extra") == 0 && out[0] == 300,
              "DraftResult returns winning metadata and pointer");

        tel.record_verify(6, 3);
        check(tel.proposals == 3 && tel.hits == 1 && tel.draft_tokens == 4 && tel.verify_tokens == 6 &&
                  tel.accepted == 3,
              "SpecTelemetry tracks proposals, hits, draft, verify, accepted");
        check(std::fabs(tel.hit_rate() - (1.0 / 3.0)) < 1e-9 && std::fabs(tel.accept_rate() - 0.75) < 1e-9,
              "SpecTelemetry computes hit_rate and accept_rate");
        tel.reset();
        check(tel.proposals == 0 && tel.hits == 0 && tel.draft_tokens == 0 && tel.hit_rate() == 0.0 &&
                  tel.accept_rate() == 0.0,
              "SpecTelemetry reset zeroes counters and avoids div-by-zero");
        extra_draft_sources().clear();
    }

    // 8. Thin host-only adapters: unbound no-op stubs and bound callbacks.
    {
        MtpAdapter mtp_stub;
        DSparkAdapter dspark_stub;
        DFly2Adapter dfly2_stub;
        int32_t out[4] = {-5, -5, -5, -5};
        int m = 99;
        check(mtp_stub.propose(nullptr, 0, 0, 4, out, &m) == 0 && m == 0 && out[0] == -5,
              "negctl: unbound MtpAdapter returns 0 and leaves out untouched");
        m = 99;
        check(dspark_stub.propose(nullptr, 0, 0, 4, out, &m) == 0 && m == 0 && out[0] == -5,
              "negctl: unbound DSparkAdapter returns 0 and leaves out untouched");
        m = 99;
        check(dfly2_stub.propose(nullptr, 0, 0, 4, out, &m) == 0 && m == 0 && out[0] == -5,
              "negctl: unbound DFly2Adapter returns 0 and leaves out untouched");

        check(std::strcmp(mtp_stub.name(), "mtp") == 0 && mtp_stub.caps().supports_slots &&
                  !mtp_stub.caps().supports_chain,
              "MtpAdapter name and caps");
        check(std::strcmp(dspark_stub.name(), "dspark") == 0 && !dspark_stub.caps().supports_chain &&
                  !dspark_stub.caps().supports_tree && dspark_stub.caps().supports_slots,
              "DSparkAdapter name and caps (supports_chain=false)");
        check(std::strcmp(dfly2_stub.name(), "dfly2") == 0 && dfly2_stub.caps().supports_tree &&
                  !dfly2_stub.caps().supports_chain && !dfly2_stub.caps().supports_slots,
              "DFly2Adapter name and caps (supports_chain=false, supports_slots=false)");

        MtpAdapter mtp_bound([](const int32_t*, int, int, int max_k, int32_t* buf, int* match) {
            if (max_k < 2) return 0;
            buf[0] = 42;
            buf[1] = 43;
            *match = 4;
            return 2;
        }, 4);
        const DraftResult r = propose_from_sources(mtp_bound, nullptr, 0, 0, 4, 2, out, nullptr);
        check(r.count == 2 && r.match == 4 && r.source_index == 0 &&
                  std::strcmp(r.source_name, "mtp") == 0 && out[0] == 42 && out[1] == 43,
              "bound MtpAdapter integrates with propose_from_sources");
    }

    // 9. R2 rework tests: min_match==0 with m==0, out==nullptr, adapter bounds & null-safety.
    {
        // min_match == 0 accepts first valid proposal with m == 0
        StubSource zero_m("zero_m", 0, 3, 77);
        int32_t out[4] = {-1, -1, -1, -1};
        int m = 99, src = 99;
        const int k0 = propose_from_sources(zero_m, nullptr, 0, 0, 4, 0, out, &m, &src);
        check(k0 == 3 && m == 0 && src == 0 && out[0] == 77 && out[2] == 79,
              "min_match == 0 accepts k > 0, m == 0 proposal");

        // out == nullptr returns 0 safely
        const DraftResult r_null = propose_from_sources(zero_m, nullptr, 0, 0, 4, 0, nullptr, nullptr);
        check(r_null.count == 0 && r_null.tokens == nullptr && r_null.source_index == -1,
              "negctl: propose_from_sources with out == nullptr returns 0");

        // Adapter ctor clamps negative max_k to 0
        MtpAdapter neg_k_adapter([](const int32_t*, int, int, int, int32_t*, int*) { return 1; }, -5);
        check(neg_k_adapter.caps().max_k == 0, "adapter ctor clamps negative max_k to 0");
        int m2 = 99;
        check(neg_k_adapter.propose(nullptr, 0, 0, 4, out, &m2) == 0 && m2 == 0,
              "negctl: adapter with clamped max_k_ == 0 returns 0 and clears match");

        // Adapter propose() enforces max_k_ cap on both input and returned k
        int seen_max_k = -1;
        DSparkAdapter cap_adapter([&](const int32_t*, int, int, int max_k, int32_t* buf, int* match) {
            seen_max_k = max_k;
            for (int i = 0; i < max_k; ++i) buf[i] = 50 + i;
            *match = 3;
            return max_k + 5;  // intentionally exceed eff_max_k
        }, 2);
        int m3 = 0;
        const int kc = cap_adapter.propose(nullptr, 0, 0, 4, out, &m3);
        check(seen_max_k == 2 && kc == 2 && m3 == 3,
              "adapter propose() caps eff_max_k and clamps returned k");

        // Adapter null out / null match safety
        check(cap_adapter.propose(nullptr, 0, 0, 4, nullptr, &m3) == 0 && m3 == 0,
              "negctl: adapter null out returns 0 and clears match");
        check(cap_adapter.propose(nullptr, 0, 0, 4, out, nullptr) == 0,
              "negctl: adapter null match returns 0 safely");

        // Adapter clears stale *match to 0 on k <= 0
        DFly2Adapter zero_adapter([](const int32_t*, int, int, int, int32_t*, int* match) {
            *match = 77;
            return 0;
        }, 4);
        int m4 = 55;
        check(zero_adapter.propose(nullptr, 0, 0, 4, out, &m4) == 0 && m4 == 0,
              "negctl: adapter clears stale *match to 0 on k <= 0");
    }

    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
