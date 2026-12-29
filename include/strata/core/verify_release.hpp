// include/strata/core/verify_release.hpp - what a released verify window's stream waits mean.
//
// #267's release_gpu_waits() raises every spin flag and polls the window's streams.  A stream query that answers
// anything but `cudaErrorNotReady` ends the polling - and an ERROR (a faulted card, a destroyed stream) is neither
// "still running" nor "finished": treating it as completion lets the engine log "the GPU finished" over a fault
// and keep lending windows to a dead card.  Ported from jesdga95/basalt@1b756af7 (MIT) as 7d8f78: the verdict is
// classified here, fail-closed, and src/core/verify.cpp asserts the code mapping against its own CUDA/HIP headers.
//
// PURE: no CUDA/HIP header, so the host unit test (tests/core/verify_release_test.cpp) compiles anywhere.
#pragma once

#include <string>

namespace strata::core::verify_detail {

/// cudaSuccess == hipSuccess and cudaErrorNotReady == hipErrorNotReady, numerically; verify.cpp static_asserts it.
inline constexpr int kReleaseCompleted = 0;
inline constexpr int kReleaseNotReady = 600;

/// Keep polling the stream while - and ONLY while - the query answers `not ready`.  A query error must propagate
/// to the caller (fail-closed), never keep the loop spinning as if the window were merely slow.
inline constexpr bool release_still_waiting(int query_status) {
#if defined(STRATA_NEGCTL_QUERY_ERROR_BUSY)   // planted break: an error looks like "still running" forever
    return query_status != kReleaseCompleted;
#else
    return query_status == kReleaseNotReady;
#endif
}

/// The note appended to a timed-out window's error.  A stream query error must name the error and must never
/// claim the GPU finished.
template <class ErrStr>
inline std::string released_note(int status, ErrStr err_str) {
#if defined(STRATA_NEGCTL_QUERY_ERROR_AS_DONE)   // planted break: every non-timeout reads as completion
    (void) err_str;
    if (status != kReleaseNotReady) return "; its GPU waits were released and the GPU finished (#267)";
    return "; its GPU waits were released but the GPU did not finish within 5 s (#267)";
#else
    if (status == kReleaseCompleted) return "; its GPU waits were released and the GPU finished (#267)";
    if (status == kReleaseNotReady) return "; its GPU waits were released but the GPU did not finish within 5 s (#267)";
    return std::string("; its GPU waits were released but the stream query failed: ") + err_str(status) + " (#267)";
#endif
}

}  // namespace strata::core::verify_detail
