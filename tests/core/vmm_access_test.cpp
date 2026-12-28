// tests/core/vmm_access_test.cpp - CPU-only unit test for Bug 3 (per-granule hipMemSetAccess).
#include "strata/core/vmm.hpp"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

std::string read_text(const std::string& path) {
    std::ifstream f(path);
    if (!f) return {};
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

std::string slice_fn(const std::string& src, const std::string& sig, const std::string& next_sig) {
    const size_t a = src.find(sig);
    if (a == std::string::npos) return {};
    const size_t b = next_sig.empty() ? src.size() : src.find(next_sig, a + sig.size());
    return src.substr(a, (b == std::string::npos ? src.size() : b) - a);
}

}  // namespace

int main(int argc, char** argv) {
    constexpr uint64_t kBase = 0x100000000ull;
    constexpr uint64_t kGran = 16ull << 20;

    // 1. Per-granule mode: [lo, hi) = [2, 6) must invoke access 4 times with exact (base + i*gran, gran)
    {
        std::vector<std::pair<uint64_t, size_t>> calls;
#if defined(STRATA_NEGCTL_VMM_SPAN)
        const bool per_granule = false;  // pre-fix bug on HIP: single spanning hipMemSetAccess
#else
        const bool per_granule = true;
#endif
        const bool ok = strata::core::vmm_set_access_range(
            kBase, kGran, 2, 6, per_granule, [&](uint64_t addr, size_t len) {
                calls.emplace_back(addr, len);
                return true;
            });
        check(ok, "per-granule [2, 6) returns true");
        check(calls.size() == 4, "per-granule [2, 6) must invoke access exactly 4 times");
        for (size_t k = 0; k < calls.size() && k < 4; ++k) {
            const uint64_t expect_addr = kBase + (uint64_t) (2 + k) * kGran;
            check(calls[k].first == expect_addr, "per-granule chunk addr mismatch");
            check(calls[k].second == (size_t) kGran, "per-granule chunk size must equal gran");
        }
    }

    // 2. Error propagation: failure on chunk k stops immediately and returns false
    {
        std::vector<std::pair<uint64_t, size_t>> calls;
        const bool ok = strata::core::vmm_set_access_range(
            kBase, kGran, 1, 5, /*per_granule=*/true, [&](uint64_t addr, size_t len) {
                calls.emplace_back(addr, len);
                return calls.size() != 3;  // fail on 3rd granule (index 3)
            });
        check(!ok, "per-granule must return false when granule k fails");
        check(calls.size() == 3, "per-granule must stop immediately on first failure");
        check(calls.back().first == kBase + 3 * kGran, "failure happened on chunk 3");
    }

    // 3. Invalid lo < 0 or gran == 0 fails closed without invoking callback
    {
        int n = 0;
        check(!strata::core::vmm_set_access_range(kBase, kGran, -1, 2, true, [&](uint64_t, size_t) {
                  ++n;
                  return true;
              }) &&
                  n == 0,
              "negative lo returns false without calling fn");
        check(!strata::core::vmm_set_access_range(kBase, 0, 0, 2, true, [&](uint64_t, size_t) {
                  ++n;
                  return true;
              }) &&
                  n == 0,
              "zero gran returns false without calling fn");
        check(!strata::core::vmm_set_access_range(kBase, kGran, -2, 2, false, [&](uint64_t, size_t) {
                  ++n;
                  return true;
              }) &&
                  n == 0,
              "negative lo (spanning) returns false without calling fn");
        check(!strata::core::vmm_set_access_range(kBase, 0, 0, 2, false, [&](uint64_t, size_t) {
                  ++n;
                  return true;
              }) &&
                  n == 0,
              "zero gran (spanning) returns false without calling fn");
    }

    // 4. Empty / inverted range is a no-op returning true
    {
        int n = 0;
        check(strata::core::vmm_set_access_range(kBase, kGran, 4, 4, true, [&](uint64_t, size_t) {
                  ++n;
                  return false;
              }) &&
                  n == 0,
              "empty range [4, 4) is no-op");
        check(strata::core::vmm_set_access_range(kBase, kGran, 5, 2, true, [&](uint64_t, size_t) {
                  ++n;
                  return false;
              }) &&
                  n == 0,
              "inverted range [5, 2) is no-op");
    }

    // 4. Spanning mode (non-HIP CUDA) issues exactly 1 spanning call
    {
        std::vector<std::pair<uint64_t, size_t>> calls;
        const bool ok = strata::core::vmm_set_access_range(
            kBase, kGran, 2, 6, /*per_granule=*/false, [&](uint64_t addr, size_t len) {
                calls.emplace_back(addr, len);
                return true;
            });
        check(ok && calls.size() == 1, "spanning mode issues 1 call");
        check(calls[0].first == kBase + 2 * kGran && calls[0].second == (size_t) (4 * kGran),
              "spanning mode covers exact [2, 6) span");
    }

    // 5. Verify live src/core/vmm.cpp routes VmmRange::set_access through vmm_set_access_range with HIP per-granule
    const std::string cpp_path = (argc > 1) ? std::string(argv[1]) : std::string("src/core/vmm.cpp");
    const std::string src = read_text(cpp_path);
    check(!src.empty(), "must be able to read vmm.cpp");
    if (!src.empty()) {
        const std::string fn = slice_fn(src, "bool VmmRange::set_access(", "bool VmmRange::commit_run(");
        check(!fn.empty(), "located VmmRange::set_access");
        check(fn.find("vmm_set_access_range(") != std::string::npos,
              "VmmRange::set_access must route through vmm_set_access_range");
        check(fn.find("__HIP_PLATFORM_AMD__") != std::string::npos && fn.find("STRATA_USE_HIP") != std::string::npos,
              "VmmRange::set_access must guard HIP per-granule mode");
        check(fn.find("(hi - lo) * a.gran") == std::string::npos,
              "VmmRange::set_access must not keep raw spanning (hi - lo) * a.gran call");
        // Verify no other raw spanning a.access calls exist in vmm.cpp
        const size_t first_access = src.find("a.access(");
        const size_t second_access = first_access == std::string::npos ? std::string::npos : src.find("a.access(", first_access + 1);
        const size_t third_access = second_access == std::string::npos ? std::string::npos : src.find("a.access(", second_access + 1);
        check(first_access != std::string::npos && second_access != std::string::npos && third_access == std::string::npos,
              "vmm.cpp should only call a.access in startup probe (1 granule) and VmmRange::set_access");
    }

    std::printf("vmm_access_test: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
