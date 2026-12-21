// UnbiasedStrata: the ExpertCache residency floor (frontend/cache_floor.hpp) without an engine.
//
//   c++ -std=c++20 -I frontend frontend/tests/cache_floor_test.cpp -o cache_floor_test && ./cache_floor_test
//
// Cases (docs/EXPERT_CACHE_RESIDENCY.md):
//   1. no flag, no floor: every geometry passes - the default changes nothing, degraded included
//   2. an engine that reports nothing (or garbage) cannot be judged: unknown, never violate
//   3. cache_degraded=1/true violates under --fail-on-degraded-cache, and the reason names the numbers
//   4. an engine without cache_degraded: degraded is derived from expert_slots < expert_slots_requested;
//      when the field IS present it wins over the derivation
//   5. --min-expert-slots refuses a full but small cache, passes at the floor exactly, and 0 means off
//   6. the floor applies even when the cache is not degraded, and both rules together refuse first on
//      degradation when --fail-on-degraded-cache is also given
#include "cache_floor.hpp"

#include <cstdio>
#include <map>
#include <string>

using strata_frontend::evaluate_cache_floor;

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

static std::map<std::string, std::string> geo(const std::string & slots,
                                              const std::string & requested = "",
                                              const std::string & degraded = "") {
    std::map<std::string, std::string> info;
    if (!slots.empty())     info["expert_slots"] = slots;
    if (!requested.empty()) info["expert_slots_requested"] = requested;
    if (!degraded.empty())  info["cache_degraded"] = degraded;
    return info;
}

int main() {
    // 1. opt-in: with neither flag set, even a hard degradation passes (this is production's default off)
    {
        const auto v = evaluate_cache_floor(geo("4187", "24576", "1"), false, 0);
        CHECK(!v.violate && !v.unknown && v.reason.empty());
        const auto m = evaluate_cache_floor(geo("10"), false, 0);
        CHECK(!m.violate && !m.unknown);
    }

    // 2. nothing to judge: unknown, and never a violation (an old engine must not be locked out)
    {
        const auto a = evaluate_cache_floor(geo(""), true, 1000);
        CHECK(!a.violate && a.unknown && a.reason.find("cannot be judged") != std::string::npos);
        const auto b = evaluate_cache_floor(geo("many"), true, 0);
        CHECK(!b.violate && b.unknown && b.reason.find("not a number") != std::string::npos);
        const auto c = evaluate_cache_floor(geo("4187x"), true, 0);   // trailing junk is not a number either
        CHECK(!c.violate && c.unknown);
    }

    // 3. the engine says degraded: refuse, and say it with the numbers
    {
        const auto v = evaluate_cache_floor(geo("4187", "24576", "1"), true, 0);
        CHECK(v.violate && !v.unknown);
        CHECK(v.reason.find("4187 slots resident of 24576 requested") != std::string::npos);
        const auto t = evaluate_cache_floor(geo("4187", "24576", "true"), true, 0);
        CHECK(t.violate);
        const auto full = evaluate_cache_floor(geo("24576", "24576", "0"), true, 0);
        CHECK(!full.violate && !full.unknown && full.reason.empty());
        const auto no_req = evaluate_cache_floor(geo("4187", "", "1"), true, 0);   // reason survives without the requested field
        CHECK(no_req.violate && no_req.reason.find("4187 slots resident") != std::string::npos);
    }

    // 4. derivation for an engine that only reports slots and the ask; the field wins when present
    {
        const auto derived = evaluate_cache_floor(geo("4187", "24576"), true, 0);
        CHECK(derived.violate && derived.reason.find("4187 slots resident of 24576 requested") != std::string::npos);
        const auto even = evaluate_cache_floor(geo("24576", "24576"), true, 0);
        CHECK(!even.violate);
        const auto field_wins = evaluate_cache_floor(geo("4187", "24576", "0"), true, 0);
        CHECK(!field_wins.violate);   // the engine owns cache_degraded; the adapter does not second-guess it
        const auto unparsed_req = evaluate_cache_floor(geo("4187", "abc"), true, 0);
        CHECK(!unparsed_req.violate && !unparsed_req.unknown);   // a junk ask is no evidence of degradation
    }

    // 5. --min-expert-slots: the production floor; exactly at the floor passes; 0 is off
    {
        const auto below = evaluate_cache_floor(geo("4187", "4187", "0"), false, 5000);
        CHECK(below.violate && below.reason.find("below the --min-expert-slots floor 5000") != std::string::npos);
        const auto exact = evaluate_cache_floor(geo("5000", "5000", "0"), false, 5000);
        CHECK(!exact.violate);
        const auto off = evaluate_cache_floor(geo("1"), false, 0);
        CHECK(!off.violate);
    }

    // 6. the floor stands on its own (not only when degraded), and with both flags the degradation
    //    reason is the one reported first
    {
        const auto m = evaluate_cache_floor(geo("4187", "4187", "0"), true, 5000);
        CHECK(m.violate && m.reason.find("expert cache is degraded") == std::string::npos
                        && m.reason.find("min-expert-slots") != std::string::npos);   // not degraded: the floor names it
        const auto d = evaluate_cache_floor(geo("4187", "24576", "1"), true, 5000);
        CHECK(d.violate && d.reason.find("24576 requested") != std::string::npos);
    }

    if (failures) {
        std::fprintf(stderr, "cache_floor_test: %d FAILURES\n", failures);
        return 1;
    }
    std::printf("cache_floor_test: all checks passed\n");
    return 0;
}
