// tests/core/q8_inline_gate_test.cpp - halo-opt-6a-max-t: the pure gate behind the inline Q8_0 WMMA prefill
// (src/prefill/q8_inline_gate.hpp) - the STRATA_PF_Q8_INLINE_MAX_T parse table and the eligibility predicate,
// host-only: no HIP, no GPU, no environment reads (the helpers are pure by contract; the parse takes the raw
// getenv string as an argument).  The engine caches this parse on init and gates strata_pf_gemm_q8f16 with the
// predicate at src/prefill/gemm.cu, so this table is the route selection at T 63..4097 exactly.
#include "q8_inline_gate.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

constexpr int64_t kUncapped = std::numeric_limits<int64_t>::max();

void expect_parse(const char* raw, int64_t want, bool want_invalid) {
    bool invalid = false;
    const int64_t got = strata_pf_parse_q8_inline_max_t(raw, &invalid);
    if (got != want || invalid != want_invalid) {
        std::printf("FAIL parse(\"%s\") -> %lld invalid=%d, want %lld invalid=%d\n",
                    raw ? raw : "(null)", (long long) got, (int) invalid, (long long) want, (int) want_invalid);
        ++fails;
    }
}

void expect_eligible(int64_t T, int64_t min_t, int64_t max_t, bool enabled, bool want) {
    const bool got = strata_pf_q8_inline_eligible(T, min_t, max_t, enabled);
    if (got != want) {
        std::printf("FAIL eligible(T=%lld, min=%lld, max=%lld, enabled=%d) -> %d, want %d\n",
                    (long long) T, (long long) min_t, (long long) max_t, (int) enabled, (int) got, (int) want);
        ++fails;
    }
}

}  // namespace

int main() {
    // ---- parse: unset / empty -> the 4096 default, not flagged
    expect_parse(nullptr, 4096, false);
    expect_parse("", 4096, false);

    // ---- parse: valid caps, exact (the default 4096 written out stays 4096; "1" is legal)
    expect_parse("1", 1, false);
    expect_parse("64", 64, false);
    expect_parse("2048", 2048, false);
    expect_parse("4096", 4096, false);
    expect_parse("16384", 16384, false);
    expect_parse("2147483647", 2147483647, false);   // INT_MAX exactly: still exact

    // ---- parse: "0" is the uncapped A/B override
    expect_parse("0", kUncapped, false);

    // ---- parse: overflow clamps to the same uncapped sentinel (beyond int range, ERANGE, LLONG_MAX)
    expect_parse("2147483648", kUncapped, false);           // INT_MAX + 1
    expect_parse("9223372036854775807", kUncapped, false);  // LLONG_MAX parses clean
    expect_parse("9223372036854775808", kUncapped, false);  // LLONG_MAX + 1 -> ERANGE
    expect_parse("99999999999999999999999", kUncapped, false);

    // ---- parse: negative / non-numeric / trailing or leading whitespace-junk fail closed to 4096, flagged
    expect_parse("-1", 4096, true);
    expect_parse("-4096", 4096, true);
    expect_parse("abc", 4096, true);
    expect_parse("4096x", 4096, true);
    expect_parse(" 4096 ", 4096, true);  // strtoll eats the leading space, the trailing one fails endptr
    expect_parse(" ", 4096, true);
    expect_parse("0x10", 4096, true);    // base 10: "0" parses, the "x10" tail is junk
    expect_parse("-9223372036854775809", 4096, true);  // negative ERANGE: fails closed like any negative

    // ---- predicate boundaries at the engine's defaults (pf_min_t 64, max_t 4096, inline on):
    //      the ABBA evidence says inline wins through 2903 and by 16k it loses; the ceiling cuts at 4096/4097.
    expect_eligible(63, 64, 4096, true, false);    // below the floor (unchanged from halo-opt-6a)
    expect_eligible(64, 64, 4096, true, true);     // the floor, inclusive
    expect_eligible(135, 64, 4096, true, true);    // mod 16 = 7, short prompt: inline
    expect_eligible(2903, 64, 4096, true, true);   // short_mixed_T1 (the +4.69% win): inline
    expect_eligible(4096, 64, 4096, true, true);   // the ceiling, inclusive
    expect_eligible(4097, 64, 4096, true, false);  // one past: scratch dequant (medium_16k / deep_context win)

    // ---- STRATA_PF_Q8_INLINE=0 always wins: disabled inline is never eligible, even uncapped
    expect_eligible(64, 64, 4096, false, false);
    expect_eligible(2903, 64, 4096, false, false);
    expect_eligible(4096, 64, kUncapped, false, false);

    // ---- uncapped override: every floor-passing T runs inline, T up to int64 max (no overflow in the compare)
    expect_eligible(4097, 64, kUncapped, true, true);
    expect_eligible(65536, 64, kUncapped, true, true);
    expect_eligible(kUncapped, 64, kUncapped, true, true);
    expect_eligible(63, 64, kUncapped, true, false);   // the floor still applies under uncapped

    // ---- a cap below the floor closes the gate entirely (fail-closed, no inverted window)
    expect_eligible(64, 64, 32, true, false);
    expect_eligible(32, 64, 32, true, false);          // T >= min fails first
    expect_eligible(4096, 64, 63, true, false);

    // ---- parse -> predicate wiring: the two paths the engine actually takes
    {
        const int64_t max_t = strata_pf_parse_q8_inline_max_t("0", nullptr);
        expect_eligible(4097, 64, max_t, true, true);   // STRATA_PF_Q8_INLINE_MAX_T=0 keeps 4097 inline
    }
    {
        bool invalid = false;
        const int64_t max_t = strata_pf_parse_q8_inline_max_t("-1", &invalid);
        CHECK(invalid);
        expect_eligible(5000, 64, max_t, true, false);  // malformed value falls back to the 4096 ceiling
    }

    std::printf(fails ? "q8_inline_gate_test: %d FAILED\n" : "q8_inline_gate_test: OK\n", fails);
    return fails ? 1 : 0;
}
