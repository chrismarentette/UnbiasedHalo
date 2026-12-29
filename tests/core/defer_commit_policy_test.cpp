// tests/core/defer_commit_policy_test.cpp - Host-only unit test for STRATA_DEFER_COMMIT default policy.
#include "strata/core/defer_commit_policy.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

int g_passed = 0;
int g_failed = 0;

void check_case(const char* name, const char* env_val, bool loop_active, bool expected) {
    const bool got = strata::core::resolve_defer_commit_enabled(env_val, loop_active);
    if (got == expected) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL [%s]: env=%s loop_active=%d got=%d expected=%d\n",
                     name, env_val ? env_val : "<null>", loop_active ? 1 : 0, got ? 1 : 0, expected ? 1 : 0);
    }
}

}  // namespace

int main() {
    // All 6 required combinations:
    check_case("loop_off_env_unset", nullptr, false, true);
    check_case("loop_off_env_0",     "0",     false, false);
    check_case("loop_off_env_1",     "1",     false, true);
    check_case("loop_on_env_unset",  nullptr, true,  false);
    check_case("loop_on_env_0",      "0",     true,  false);
    check_case("loop_on_env_1",      "1",     true,  true);

    // Extra edge case: empty string treated as unset.
    check_case("loop_off_env_empty", "",      false, true);
    check_case("loop_on_env_empty",  "",      true,  false);

    std::printf("defer_commit_policy_test: %d/%d passed\n", g_passed, g_passed + g_failed);
    return g_failed == 0 ? 0 : 1;
}
