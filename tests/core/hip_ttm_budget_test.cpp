// tests/core/hip_ttm_budget_test.cpp - the Linux TTM pinned-memory budget (hip_ttm_budget.hpp), CPU only.
//
// Pins: cap enforcement, deduction of already-pinned bytes, the zero/missing-sysfs graceful fallback,
// overflow safety, and the process ledger's charge/release/reserve accounting. No GPU, no root, no /sys:
// the sysfs surface is exercised through fixture files under the temp directory.
#include "strata/core/hip_ttm_budget.hpp"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using strata::core::ttm::admit;
using strata::core::ttm::parse_pages_limit;
using strata::core::ttm::read_pages_limit;
using strata::core::ttm::sat_add;
using strata::core::ttm::PinnedBudget;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}

std::string write_fixture(const char* name, const std::string& body) {
    const std::string path = std::string("/tmp/hip_ttm_budget_test.") + name;
    std::ofstream f(path);
    f << body;
    return path;
}

void test_parse() {
    constexpr uint64_t P = 4096;
    // a real cap: pages * page size
    const auto c = parse_pages_limit("3775727\n", P);
    check(c.limited && c.bytes == 3775727ull * P, "positive page count is a cap");
    // signed/auto and garbage degrade to unlimited, never to "pin nothing"
    check(!parse_pages_limit("-1\n", P).limited, "-1 (auto) is unlimited");
    check(!parse_pages_limit("0\n", P).limited, "zero is unlimited");
    check(!parse_pages_limit("", P).limited, "empty is unlimited");
    check(!parse_pages_limit("not-a-number", P).limited, "garbage is unlimited");
    check(!parse_pages_limit("  \n", P).limited, "whitespace is unlimited");
    check(!parse_pages_limit("12", 0).limited, "page_size 0 is unlimited, not a divide trap");
    // overflow safety: a page count whose byte product would wrap saturates to ~0 instead of a small cap
    const auto huge = parse_pages_limit("9223372036854775807", P);
    check(huge.limited && huge.bytes == ~uint64_t(0), "pages*page_size saturates, never wraps");
    check(sat_add(~uint64_t(0) - 3, 10) == ~uint64_t(0), "sat_add saturates");
}

void test_admit() {
    constexpr uint64_t G = 1ull << 30;
    // cap enforcement: 100 G cap, 4 G headroom, 50 G already pinned -> exactly 46 G of room
    check(admit(100 * G, 4 * G, 50 * G, 40 * G) == 40 * G, "a request that fits is admitted whole");
    check(admit(100 * G, 4 * G, 50 * G, 46 * G) == 46 * G, "the exact remainder is admitted");
    check(admit(100 * G, 4 * G, 50 * G, 47 * G) == 46 * G, "a request over the room is trimmed to the room");
    check(admit(100 * G, 4 * G, 96 * G, 1) == 0, "used at the line admits nothing");
    check(admit(100 * G, 4 * G, 130 * G, 8 * G) == 0, "used past the line admits nothing, no wrap");
    // the graceful fallback: no cap -> everything passes, even absurd sizes
    check(admit(0, 4 * G, 900 * G, 300 * G) == 300 * G, "cap 0 is unlimited");
    check(admit(0, 4 * G, ~uint64_t(0), ~uint64_t(0)) == ~uint64_t(0), "unlimited passes saturating sizes");
    // headroom at or above the cap leaves nothing to spend, and 0-byte requests are free everywhere
    check(admit(2 * G, 4 * G, 0, G) == 0, "cap below headroom admits nothing");
    check(admit(100 * G, 4 * G, 10 * G, 0) == 0, "a zero request is admitted (0 bytes)");
}

void test_sysfs_fallback() {
    constexpr uint64_t P = 4096;
    const std::string ok = write_fixture("cap", "262144\n");
    const auto c = read_pages_limit(ok, P);
    check(c.limited && c.bytes == 262144ull * P, "fixture sysfs file is read");
    // a missing file is the no-amdgpu/CI/Windows case: unlimited, no error, no crash
    const auto missing = read_pages_limit("/tmp/hip_ttm_budget_test.does-not-exist", P);
    check(!missing.limited && missing.bytes == 0, "missing sysfs file degrades to unlimited");
    const std::string garbage = write_fixture("garbage", "garbage-bytes\n");
    check(!read_pages_limit(garbage, P).limited, "unreadable content degrades to unlimited");
}

void test_ledger() {
    PinnedBudget& b = PinnedBudget::instance();
    const uint64_t before = b.used();
    b.charge(1u << 20);
    check(b.used() == before + (1u << 20), "charge is deducted from the room");
    b.release(1u << 20);
    check(b.used() == before, "release hands the bytes back");
    b.release(1ull << 40);   // a bogus double release must clamp at 0, never underflow the ledger
    check(b.used() == 0 || b.used() == before, "release clamps at zero");
    // reserve_exact is all-or-nothing; 0 bytes is free on every machine, capped or not
    check(b.reserve_exact(0), "a zero-byte reservation always succeeds");
    const uint64_t got = b.reserve(4096);
    check(got == 4096 || got == 0, "reserve returns either the whole room-limited part or nothing");
    if (got) b.release(got);
    if (b.cap().limited) {
        // on a machine WITH an explicit cap the budget must be able to say no: ask for more than exists
        check(!b.reserve_exact(b.cap().bytes * 2), "over-cap request refused on a capped machine");
    } else {
        // without a cap nothing is ever refused (the pass-through contract)
        check(b.reserve_exact(1ull << 40), "unlimited machine admits anything");
        b.release(1ull << 40);
    }
    b.release(b.used());   // leave the ledger where the test found it
}
}  // namespace

int main() {
    test_parse();
    test_admit();
    test_sysfs_fallback();
    test_ledger();
    std::printf("hip_ttm_budget_test: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
