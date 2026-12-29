// include/strata/core/hip_ttm_budget.hpp - the Linux TTM budget for GPU-mapped PINNED host memory.
//
// WHY THIS EXISTS.  On Linux/AMDGPU (amdgpu + TTM, i.e. every ROCm build), host memory the GPU may touch -
// `cudaHostRegister`/`cudaHostAlloc` (HIP: `hipHostRegister`/`hipHostMalloc`) - is accounted against the TTM
// page pool, and the pool is capped by the `ttm` module parameter `pages_limit`, readable at
//
//     /sys/module/ttm/parameters/pages_limit        (decimal page count; negative = no explicit cap)
//
// Going over that cap is NOT a clean allocation refusal the way a WDDM shared-segment refusal is: the driver
// keeps the mappings and pages them through swap.  A 128k-1M context pins tens of GiB of host KV
// (layer.cpp's `kv_host_alloc`) on top of the expert arena's registered prefix (pinned.cu), the box starts
// thrashing, every GPU touch fault-in stalls, and the display engine's 60 s watchdog fires an unkillable OOM
// long before any allocator returned a failure.  The upstream fix this mirrors (Niko1221/Strata@f7ab8eb4)
// treats the cap as a BUDGET the engine spends on purpose: pin what fits under it with headroom, refuse the
// rest politely (the caller's message is "lower the context"), and never discover the cap by thrashing into it.
//
// The budget is PROCESS-WIDE and cumulative: the expert arena CHARGES its registered bytes, the KV host copy
// RESERVES against what is left.  A machine without the module file (no amdgpu, a CI box, Windows) reports
// "unlimited" and every call is a pass-through: zero behaviour change off the affected platform.
//
// Pure C++17; the math is free functions of its arguments so the unit test (tests/core/hip_ttm_budget_test.cpp)
// pins cap enforcement, deduction, missing-sysfs fallback and overflow safety without a GPU or root.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>

#if !defined(_WIN32)
#include <unistd.h>   // sysconf(_SC_PAGESIZE)
#endif

namespace strata::core::ttm {

/// What the kernel says about the TTM page pool. `limited == false` (bytes == 0) means NO explicit cap was
/// found: the file is missing, unreadable, garbage, or negative ("-1"/"auto" module defaults) - all of them
/// degrade to "unlimited", never to "pin nothing".
struct TtmCap {
    uint64_t bytes = 0;
    bool limited = false;
};

/// Headroom the engine keeps FREE below the cap: the TTM pool is not ours alone (device BOs, other processes,
/// whatever the driver maps after us), and the WDDM analogue in pinned.cu keeps the same 4 GiB in reserve.
inline constexpr uint64_t kTtmHeadroomBytes = 4ull << 30;

/// `a + b`, saturating at UINT64_MAX - a byte count that overflows a uint64_t is "unbounded" for a budget,
/// never a wraparound into "fits".
inline uint64_t sat_add(uint64_t a, uint64_t b) {
    return b > ~uint64_t(0) - a ? ~uint64_t(0) : a + b;
}

/// Parse the sysfs body: one decimal page count, optional sign, surrounding whitespace ignored.
/// Limited iff the value is positive AND finite: "", "abc", "-1", "0" and any parse failure are unlimited;
/// a positive count is multiplied by `page_size` with saturating math.
inline TtmCap parse_pages_limit(const std::string& text, uint64_t page_size) {
    TtmCap cap;
    if (page_size == 0) return cap;
    const char* p = text.c_str();
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
    if (*p == '+' || *p == '-') return cap;   // signed: only a positive count can be a real cap
    const long long pages = std::strtoll(p, nullptr, 10);
    if (pages <= 0) return cap;
    cap.limited = true;
    cap.bytes = (uint64_t)pages > ~uint64_t(0) / page_size ? ~uint64_t(0) : (uint64_t)pages * page_size;
    return cap;
}

/// Read the cap from `path` (default: the ttm module parameter). A missing or unreadable file is unlimited,
/// not an error. `page_size` 0 asks the OS (fallback 4096 where sysconf is not available, e.g. Windows).
inline TtmCap read_pages_limit(const std::string& path = "/sys/module/ttm/parameters/pages_limit",
                               uint64_t page_size = 0) {
    if (page_size == 0) {
#if defined(_WIN32)
        page_size = 4096;
#else
        const long ps = sysconf(_SC_PAGESIZE);
        page_size = ps > 0 ? (uint64_t)ps : 4096;
#endif
    }
    std::ifstream f(path);
    if (!f.is_open()) return TtmCap{};
    std::string text;
    std::getline(f, text);
    return parse_pages_limit(text, page_size);
}

/// THE BUDGET MATH, pure. How much of `request_bytes` is admitted given the cap, the headroom it must leave
/// free, and what this process already charged. cap_bytes == 0: unlimited -> the whole request.
/// Never over-subscribes: admitted + used never exceeds cap - headroom; returns 0 once `used_bytes` alone is
/// at or past that line. All comparisons, no unguarded addition: overflow-safe for any inputs.
inline uint64_t admit(uint64_t cap_bytes, uint64_t headroom_bytes, uint64_t used_bytes, uint64_t request_bytes) {
    if (cap_bytes == 0) return request_bytes;                       // unlimited
    const uint64_t allowed = cap_bytes > headroom_bytes ? cap_bytes - headroom_bytes : 0;
    if (used_bytes >= allowed) return 0;
    const uint64_t room = allowed - used_bytes;
    return request_bytes < room ? request_bytes : room;
}

/// Result of querying the TTM pin cap for a request of `bytes`: separates "capped" from "room remaining"
/// so `capped == true && room_bytes == 0` can never collide with an uncapped `0` sentinel.
struct TtmCapResult {
    bool capped = false;
    uint64_t room_bytes = 0;
};

/// Compute whether `cap` constrains a pin request of `bytes` and how many bytes remain.
/// When `!cap.limited`, returns `{false, 0}` (uncapped pass-through).
/// When `cap.limited` and `room < bytes`, returns `{true, room}` (including `{true, 0}` when exhausted).
inline TtmCapResult compute_pin_cap(const TtmCap& cap, uint64_t headroom_bytes, uint64_t used_bytes, uint64_t bytes) {
    if (!cap.limited) return TtmCapResult{false, 0};
    const uint64_t room = cap.bytes == 0 ? 0 : admit(cap.bytes, headroom_bytes, used_bytes, bytes);
    if (room < bytes) return TtmCapResult{true, room};
    return TtmCapResult{false, 0};
}

/// The process-wide ledger of GPU-mapped pinned host bytes against the TTM cap. The cap is read ONCE, on
/// first use (module parameters do not move under a running process).
class PinnedBudget {
public:
    static PinnedBudget& instance() {
        static PinnedBudget b;
        return b;
    }

    /// Isolated budget with an explicit cap and headroom (for unit tests).
    explicit PinnedBudget(TtmCap cap, uint64_t headroom_bytes = kTtmHeadroomBytes)
        : cap_(cap), headroom_bytes_(headroom_bytes) {}

    const TtmCap& cap() const { return cap_; }
    uint64_t used() const { return used_.load(std::memory_order_relaxed); }

    /// Query whether this budget constrains a pin request of `bytes`, keeping `capped` distinct from `room_bytes`.
    TtmCapResult pin_cap(uint64_t bytes) const {
        return compute_pin_cap(cap_, headroom_bytes_, used(), bytes);
    }

    /// Charge `bytes` unconditionally (an allocation that was already made and registered).
    void charge(uint64_t bytes) {
        uint64_t u = used_.load(std::memory_order_relaxed);
        while (!used_.compare_exchange_weak(u, sat_add(u, bytes), std::memory_order_relaxed)) {
        }
    }

    /// Hand `bytes` back (clamped at 0: a double release cannot underflow the counter into "room").
    void release(uint64_t bytes) {
        uint64_t u = used_.load(std::memory_order_relaxed);
        while (!used_.compare_exchange_weak(u, u > bytes ? u - bytes : 0, std::memory_order_relaxed)) {
        }
    }

    /// Admit as much of `request_bytes` as the budget holds, atomically charging the admitted part, and return
    /// it (the whole request when unlimited). Callers that cannot pin partially must use `reserve_exact()`.
    uint64_t reserve(uint64_t request_bytes) {
        if (request_bytes == 0) return 0;
        uint64_t u = used_.load(std::memory_order_relaxed);
        for (;;) {
            const uint64_t got = compute_admit(u, request_bytes);
            if (got == 0) return 0;
            if (used_.compare_exchange_weak(u, sat_add(u, got), std::memory_order_relaxed)) {
                return got;
            }
        }
    }

    /// All-or-nothing atomic reservation: true (and charged) only when the WHOLE request fits.
    /// On failure, `used_` is completely unchanged (zero partial charge). `request_bytes == 0` is true, free.
    bool reserve_exact(uint64_t request_bytes) {
        if (request_bytes == 0) return true;
        uint64_t u = used_.load(std::memory_order_relaxed);
        for (;;) {
            const uint64_t got = compute_admit(u, request_bytes);
            if (got < request_bytes) return false;
            if (used_.compare_exchange_weak(u, sat_add(u, request_bytes), std::memory_order_relaxed)) {
                return true;
            }
        }
    }

private:
    PinnedBudget() : cap_(read_pages_limit()), headroom_bytes_(kTtmHeadroomBytes) {}
    uint64_t compute_admit(uint64_t u, uint64_t request_bytes) const {
        if (!cap_.limited) return request_bytes;
        if (cap_.bytes == 0) return 0;
        return admit(cap_.bytes, headroom_bytes_, u, request_bytes);
    }
    TtmCap cap_;
    uint64_t headroom_bytes_;
    std::atomic<uint64_t> used_{0};
};

// ---- the two calls the engine makes ---------------------------------------------------------------
// Charge a pin that was already made (the arena's registered prefix); release it when the arena dies.
inline void budget_charge(uint64_t bytes) { PinnedBudget::instance().charge(bytes); }
inline void budget_release(uint64_t bytes) { PinnedBudget::instance().release(bytes); }
// Ask before pinning the next host KV copy: false = it would push past the TTM pool, do not pin it.
inline bool budget_reserve_pinned(uint64_t bytes) { return PinnedBudget::instance().reserve_exact(bytes); }

}  // namespace strata::core::ttm
