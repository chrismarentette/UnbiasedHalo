// include/strata/core/refill_drain.hpp - drain a failed expert refill before its slots can be reused.
//
// A refill queues host-to-device copies into slots that are on their way back from the prompt tier to the expert
// cache (or being refilled after a VRAM shrink).  When a fill fails part-way through the loop, the copies already
// ACCEPTED are still in flight: returning false without draining lets the next borrower take those slots while the
// stale copy is still writing them - corruption on the device and on the host bookkeeping beside it.  The drain:
// confirm the stream, escalate a failed stream wait to a device wait, and if even the device wait fails the card
// is faulted beyond any host-side recovery (wedged: the caller retires the process, the way the serve watchdog
// and the DMA upload already do).  Ported from jesdga95/basalt@11ff19f7 (MIT) as 7d8f78; the borrowed-slot records
// of the failed loan stay with the loan (basalt@0c8a8fdd) - UnbiasedHalo's refill paths already keep `lent` intact
// on every failure and only clear it after a completed wait.
//
// PURE: no CUDA or HIP header is included here, so the host unit test (tests/core/refill_drain_test.cpp) can fake
// both calls; expert_cache.cpp asserts the numeric mapping (0 == cudaSuccess == hipSuccess) at compile time.
#pragma once

#include <cstddef>

namespace strata::core::refill_detail {

/// The success code of a stream/device synchronisation on both CUDA and HIP.
inline constexpr int kDrainSuccess = 0;

enum class RefillDrain {
    completed,             ///< the stream wait succeeded: every accepted copy has landed
    drained_after_fault,   ///< the stream wait failed but the device wait completed: nothing is in flight anymore
    wedged                 ///< neither wait completed: the device is faulted; its memory reads mean nothing
};

/// The drain of an accepted-and-failed refill.  `stream_sync` / `device_sync` return the CUDA/HIP error code as
/// an int (0 = success).  A stream-wait failure escalates to the device; a device-wait failure is unrecoverable.
template <class StreamSync, class DeviceSync>
inline RefillDrain drain_failed_refill(StreamSync stream_sync, DeviceSync device_sync) {
#if defined(STRATA_NEGCTL_NO_DRAIN)   // planted break (7d8f78 negctl): pretend the queue drained itself
    (void) stream_sync;
    (void) device_sync;
    return RefillDrain::completed;
#else
    if (stream_sync() == kDrainSuccess) return RefillDrain::completed;
    if (device_sync() == kDrainSuccess) return RefillDrain::drained_after_fault;
    return RefillDrain::wedged;
#endif
}

/// Only a refill that had AT LEAST ONE copy accepted needs a drain: a failure on the very first fill (a bad slot,
/// a null blob, a refused copy) queued nothing.
inline constexpr bool refill_needs_drain(bool any_copy_accepted) {
#if defined(STRATA_NEGCTL_DRAIN_ALWAYS_IGNORED)   // planted break: never drain, accepted copies or not
    (void) any_copy_accepted;
    return false;
#else
    return any_copy_accepted;
#endif
}

/// Record whether a partial-piece fill queued at least one piece before failing, so the caller drains even when
/// the very first slot fails mid-piece (7d8f78 R2 C2-1).
inline constexpr bool partial_fill_needs_drain(bool prev_queued, int pieces_queued) {
#if defined(STRATA_NEGCTL_PARTIAL_PIECE_SKIP_DRAIN)   // planted break: ignore pieces accepted on the failing slot
    (void) pieces_queued;
    return prev_queued;
#else
    return prev_queued || pieces_queued > 0;
#endif
}

/// Multi-stage refill: issue every stage, then wait on every issued stage.  On any issue or wait failure, drain
/// all other already-issued stages before returning false (7d8f78 R2 C2-2).
template <class Stage, class IssueFn, class WaitFn, class DrainFn>
inline bool refill_stages(Stage* stages, std::size_t count, IssueFn issue, WaitFn wait, DrainFn drain) {
    std::size_t issued = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (!issue(stages[i])) {
#if !defined(STRATA_NEGCTL_MULTISTAGE_SKIP_DRAIN)   // planted break: leave earlier stages undrained
            for (std::size_t j = 0; j < issued; ++j) drain(stages[j]);
#else
            (void) drain;
#endif
            return false;
        }
        ++issued;
    }
    for (std::size_t i = 0; i < issued; ++i) {
        if (!wait(stages[i])) {
#if !defined(STRATA_NEGCTL_MULTISTAGE_SKIP_DRAIN)   // planted break: leave remaining stages undrained
            for (std::size_t j = i + 1; j < issued; ++j) drain(stages[j]);
#else
            (void) drain;
#endif
            return false;
        }
    }
    return true;
}

/// Commit staged residency updates and evicted-record swap only after sync_queued succeeds (7d8f78 R2 C2-3).
template <class CommitFn>
inline bool commit_refill_if_synced(bool synced, CommitFn commit) {
#if defined(STRATA_NEGCTL_COMMIT_BEFORE_SYNC)   // planted break: mutate state even when sync fails
    commit();
    return synced;
#else
    if (!synced) return false;
    commit();
    return true;
#endif
}

}  // namespace strata::core::refill_detail
