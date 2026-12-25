#pragma once
// STRATA_HOST_GAP=1 (measurement only, host-side only): the host wall time of each graph dispatch on the decode path
// and of each host-blocked interval between them, per stage, printed every STRATA_HOST_GAP_EVERY (default 300)
// served rounds with a line of per-stage averages like the MTP profile's.  The stage set follows the decode
// path's graph banks: the drafter's round and its steps, the verify window (plain or doorbell-released), its commit
// graph, the sampler (captured inside the verify window today — its own stage is here for the day it leaves), and
// the host waits between (the draft round's stream syncs and the commit event waits).  Off (the default): GapTimer
// caches one bool, records nothing, and no behavior changes.  U3-A (wave 2 U-A): this is the measurement the wave-2
// plan's host-dispatch lever hangs on — a further capture extension opens only on a measured gap, not on a guess.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::core {

enum GapStage : int { kGapRound = 0, kGapStep, kGapVerify, kGapCommit, kGapSampler, kGapHostWait, kGapCount };

inline const char* gap_stage_name(int s) {
    static const char* const kNames[kGapCount] = {"round", "step", "verify", "commit", "sampler", "host_wait"};
    return (unsigned) s < (unsigned) kGapCount ? kNames[s] : "?";
}

// The accounting itself is plain atomics over one process — the doorbell launch threads and the service threads all
// report here; a stage's count is how many dispatches/wait intervals ran, its ns is their total host wall time.
struct HostGapProfiler {
    bool on = false;
    int every = 300;
    std::atomic<uint64_t> ns[kGapCount] = {};
    std::atomic<uint64_t> cnt[kGapCount] = {};
    std::atomic<uint64_t> windows{0};

    HostGapProfiler() {
        const char* e = std::getenv("STRATA_HOST_GAP");
        on = e != nullptr && e[0] == '1';
        const char* w = std::getenv("STRATA_HOST_GAP_EVERY");
        if (w != nullptr && w[0] != 0) {
            const int n = std::atoi(w);
            if (n > 0) every = n;
        }
    }

    void record(int stage, uint64_t nanos) {
        if (!on || stage < 0 || stage >= kGapCount) return;
        ns[stage].fetch_add(nanos, std::memory_order_relaxed);
        cnt[stage].fetch_add(1, std::memory_order_relaxed);
    }

    // One call per served draft round (the round and chain exits of the drafter): the cadence counts rounds, so the
    // printed averages are per round.
    void note_window() {
        if (!on) return;
        if ((windows.fetch_add(1, std::memory_order_relaxed) + 1) % (uint64_t) every == 0) report();
    }

    // Per stage: mean host µs per round and mean dispatches (or waits) per round over the rounds since the last
    // print.  A stage that saw nothing is left out.  Exchanges every accumulator, so two printers cannot double-count.
    void report() {
        const uint64_t w = windows.exchange(0);
        if (w == 0) return;
        std::string out;
        char b[96];
        double tot = 0;
        for (int i = 0; i < kGapCount; ++i) {
            const uint64_t n = cnt[i].exchange(0);
            const double us = (double) ns[i].exchange(0) / 1e3 / (double) w;
            if (n == 0) continue;
            tot += us;
            std::snprintf(b, sizeof b, " %s %.1f/%.2f", gap_stage_name(i), us, (double) n / (double) w);
            out += b;
        }
        std::fprintf(stderr, "strata host gap (us per round over %llu, avg us/launches):%s | total %.1f\n",
                     (unsigned long long) w, out.c_str(), tot);
    }

    static HostGapProfiler& global() {
        static HostGapProfiler g;
        return g;
    }
};

// RAII host stopwatch for one dispatch or one blocked interval: starts on construction, records on stop() — or on
// destruction, so an error return between the two still records the launch it spent.  stop() is idempotent.
struct GapTimer {
    using Clock = std::chrono::steady_clock;
    HostGapProfiler* p;
    int stage;
    Clock::time_point t0;
    bool done;

    explicit GapTimer(int s)
        : p(HostGapProfiler::global().on ? &HostGapProfiler::global() : nullptr), stage(s), t0(Clock::now()),
          done(false) {}
    void stop() {
        if (p != nullptr && !done) {
            p->record(stage, (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
            done = true;
        }
    }
    ~GapTimer() { stop(); }
};

}  // namespace strata::core
