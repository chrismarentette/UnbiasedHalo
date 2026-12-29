// tests/core/hip_ttm_budget_test.cpp - the Linux TTM pinned-memory budget (hip_ttm_budget.hpp), CPU only.
//
// Pins: cap enforcement, deduction of already-pinned bytes, the zero/missing-sysfs graceful fallback,
// overflow safety, atomic reserve_exact failure (no partial charge), explicit capped/room==0 separation,
// and the process ledger's charge/release/reserve accounting. No GPU, no root, no /sys: the sysfs surface
// is exercised through RAII fixture files under std::filesystem::temp_directory_path().
#include "strata/core/hip_ttm_budget.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

using strata::core::ttm::admit;
using strata::core::ttm::compute_pin_cap;
using strata::core::ttm::parse_pages_limit;
using strata::core::ttm::read_pages_limit;
using strata::core::ttm::sat_add;
using strata::core::ttm::PinnedBudget;
using strata::core::ttm::TtmCap;
using strata::core::ttm::TtmCapResult;

namespace {
namespace fs = std::filesystem;

int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}

fs::path unique_temp_path(const char* name) {
    static std::atomic<uint64_t> seq{0};
    const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
    const auto ticks = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
    return fs::temp_directory_path() /
           ("hip_ttm_budget_test." + std::to_string(ticks) + "." + std::to_string(id) + "." + name);
}

class TempFixture {
public:
    TempFixture(const char* name, const std::string& body) : path_(unique_temp_path(name)) {
        std::ofstream f(path_);
        f << body;
    }
    ~TempFixture() {
        std::error_code ec;
        fs::remove(path_, ec);
    }
    TempFixture(const TempFixture&) = delete;
    TempFixture& operator=(const TempFixture&) = delete;
    std::string str() const { return path_.string(); }

private:
    fs::path path_;
};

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

void test_pin_cap_zero_room() {
    constexpr uint64_t M = 1ull << 20;
    // Uncapped pass-through
    const TtmCapResult uncapped = compute_pin_cap(TtmCap{0, false}, 4 * M, 100 * M, 16 * M);
    check(!uncapped.capped && uncapped.room_bytes == 0, "unlimited cap reports uncapped");
    // Capped with enough room -> does not constrain this request
    const TtmCapResult fits = compute_pin_cap(TtmCap{100 * M, true}, 4 * M, 20 * M, 16 * M);
    check(!fits.capped, "capped request that fits is not constrained");
    // Capped with partial room -> capped == true and exact remaining room
    const TtmCapResult partial = compute_pin_cap(TtmCap{100 * M, true}, 4 * M, 90 * M, 16 * M);
    check(partial.capped && partial.room_bytes == 6 * M, "partial room reports capped with exact bytes");
    // B2: capped with 0 bytes remaining MUST report capped == true && room_bytes == 0 (never bypass as uncapped)
    const TtmCapResult zero_room = compute_pin_cap(TtmCap{100 * M, true}, 4 * M, 96 * M, 16 * M);
    check(zero_room.capped && zero_room.room_bytes == 0, "room == 0 stays capped (never bypasses)");
    const TtmCapResult over_line = compute_pin_cap(TtmCap{100 * M, true}, 4 * M, 120 * M, 16 * M);
    check(over_line.capped && over_line.room_bytes == 0, "used past line stays capped at 0");
    // Same check through PinnedBudget::pin_cap()
    PinnedBudget b(TtmCap{10 * M, true}, 4 * M);
    b.charge(6 * M);
    const TtmCapResult exhausted = b.pin_cap(M);
    check(exhausted.capped && exhausted.room_bytes == 0, "PinnedBudget::pin_cap reports capped at 0 room");
}

void test_reserve_exact_no_partial_leak() {
    constexpr uint64_t M = 1ull << 20;
    // B1: 100 MiB cap, 40 MiB headroom -> 60 MiB usable
    PinnedBudget b(TtmCap{100 * M, true}, 40 * M);
    // Request larger than total room must fail WITHOUT charging anything
    check(!b.reserve_exact(70 * M), "over-room reserve_exact fails");
    check(b.used() == 0, "failed reserve_exact leaves used() unchanged (0)");
    // Charge 50 MiB -> 10 MiB remaining; asking for 20 MiB must fail and leave used() at 50 MiB
    b.charge(50 * M);
    check(!b.reserve_exact(20 * M), "partial-fit reserve_exact fails");
    check(b.used() == 50 * M, "failed partial reserve_exact leaks zero bytes");
    // Subsequent valid reserve for the full remaining 10 MiB must succeed
    check(b.reserve_exact(10 * M), "valid reserve_exact succeeds after failed attempt");
    check(b.used() == 60 * M, "valid reserve_exact charges exact bytes");
    // Budget now exhausted: 1 more byte fails cleanly with used() unchanged
    check(!b.reserve_exact(1), "exhausted reserve_exact fails");
    check(b.used() == 60 * M, "exhausted failed reserve_exact leaves used() unchanged");
    // Partial reserve() also returns 0 when exhausted and leaves used() unchanged
    check(b.reserve(16 * M) == 0 && b.used() == 60 * M, "exhausted reserve returns 0 without charging");
    // Limited cap with 0 bytes fails closed
    PinnedBudget zero_cap(TtmCap{0, true}, 0);
    check(!zero_cap.reserve_exact(1) && zero_cap.used() == 0, "limited 0-byte cap refuses reserve_exact");
    check(zero_cap.reserve(1) == 0 && zero_cap.used() == 0, "limited 0-byte cap refuses reserve");
    check(zero_cap.reserve_exact(0), "0-byte reserve_exact still succeeds");
}

void test_sysfs_fallback() {
    constexpr uint64_t P = 4096;
    const TempFixture ok("cap", "262144\n");
    const auto c = read_pages_limit(ok.str(), P);
    check(c.limited && c.bytes == 262144ull * P, "fixture sysfs file is read");
    // a missing file is the no-amdgpu/CI/Windows case: unlimited, no error, no crash
    const auto missing = read_pages_limit(unique_temp_path("does-not-exist").string(), P);
    check(!missing.limited && missing.bytes == 0, "missing sysfs file degrades to unlimited");
    const TempFixture garbage("garbage", "garbage-bytes\n");
    check(!read_pages_limit(garbage.str(), P).limited, "unreadable content degrades to unlimited");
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
    test_pin_cap_zero_room();
    test_reserve_exact_no_partial_leak();
    test_sysfs_fallback();
    test_ledger();
    std::printf("hip_ttm_budget_test: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
