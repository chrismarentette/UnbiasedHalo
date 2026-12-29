// tests/core/verify_release_test.cpp - host-only unit test for the released-window diagnostics
// (strata/core/verify_release.hpp, jesdga95/basalt@1b756af7 ported as 7d8f78): a stream query error during
// release_gpu_waits must propagate as an error - never as "the GPU finished", and never as "still busy".
//
// Planted negative controls:
//   -DSTRATA_NEGCTL_QUERY_ERROR_BUSY    : an error keeps the poll waiting => the poll-verdict checks MUST fail (RED)
//   -DSTRATA_NEGCTL_QUERY_ERROR_AS_DONE : an error prints as completion   => the note checks MUST fail (RED)
#include "strata/core/verify_release.hpp"

#include <cstdio>
#include <string>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

using strata::core::verify_detail::kReleaseCompleted;
using strata::core::verify_detail::kReleaseNotReady;
using strata::core::verify_detail::release_still_waiting;
using strata::core::verify_detail::released_note;

constexpr int kLaunchFailure = 7;   // cudaErrorLaunchFailure-shaped: anything but Success and NotReady

auto fake_err_str = [](int code) { return std::string("fake-error-") + std::to_string(code); };

}  // namespace

int main() {
    // the polling verdict: only "not ready" keeps the wait loop spinning
    check(release_still_waiting(kReleaseNotReady), "not ready keeps polling");
    check(!release_still_waiting(kReleaseCompleted), "a finished stream stops the poll");
    check(!release_still_waiting(kLaunchFailure), "a stream query ERROR stops the poll - it must propagate, not hang");

    // the note: three verdicts, three distinct sentences
    const std::string done = released_note(kReleaseCompleted, fake_err_str);
    check(done.find("GPU finished") != std::string::npos, "a completed stream says the GPU finished");
    check(done.find("did not finish") == std::string::npos, "a completed stream does not claim a timeout");

    const std::string timeout = released_note(kReleaseNotReady, fake_err_str);
    check(timeout.find("did not finish") != std::string::npos, "a timed-out stream says it did not finish");
    check(timeout.find("GPU finished;") == std::string::npos &&
          timeout.find("query failed") == std::string::npos, "a timeout is not a completion and not a fault");

    const std::string faulted = released_note(kLaunchFailure, fake_err_str);
    check(faulted.find(fake_err_str(kLaunchFailure)) != std::string::npos, "a stream query error names the error");
    check(faulted.find("query failed") != std::string::npos, "a stream query error says the query failed");
    check(faulted.find("GPU finished") == std::string::npos, "a stream query error NEVER claims the GPU finished");

    std::printf("verify_release_test: %s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
