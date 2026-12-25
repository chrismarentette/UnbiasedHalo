// STRATA_HOST_GAP accounting (U3-A): the profiler is host-only measurement, so this test needs no GPU, no model and
// no runtime — it pins the env toggles, the per-stage accumulation, the idempotent stop, the bounds guard, the
// per-window report cadence and the accumulator reset, plus the printed line's shape.
#include "strata/core/host_gap.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <iostream>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#include <stdlib.h>
#define SET_ENV(k, v) _putenv_s((k), (v))
#define UNSET_ENV(k) _putenv_s((k), "")
#else
#include <fcntl.h>
#include <unistd.h>
#define SET_ENV(k, v) ::setenv((k), (v), 1)
#define UNSET_ENV(k) ::unsetenv((k))
#endif

using strata::core::GapStage;
using strata::core::GapTimer;
using strata::core::HostGapProfiler;

namespace {

void require(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }

void spin_ms(double ms) {
    const auto t0 = GapTimer::Clock::now();
    while (std::chrono::duration<double, std::milli>(GapTimer::Clock::now() - t0).count() < ms) {
    }
}

// The off profiler records nothing (and a GapTimer against it does not even read the clock).
void test_off_is_inert() {
    SET_ENV("STRATA_HOST_GAP", "0");
    HostGapProfiler p;
    require(!p.on, "off: toggle parsed as on");
    p.record(strata::core::kGapVerify, 1234);
    p.note_window();
    require(p.ns[strata::core::kGapVerify].load() == 0, "off: record() accumulated");
    require(p.windows.load() == 0, "off: note_window() counted");
}

// Toggle parsing: only "1" enables; STRATA_HOST_GAP_EVERY overrides the cadence, garbage keeps the default.
void test_env_parsing() {
    SET_ENV("STRATA_HOST_GAP", "1");
    HostGapProfiler on;
    require(on.on, "on: toggle parsed as off");
    require(on.every == 300, "on: default cadence is not 300");
    SET_ENV("STRATA_HOST_GAP_EVERY", "17");
    HostGapProfiler seventeen;
    require(seventeen.every == 17, "EVERY: 17 ignored");
    SET_ENV("STRATA_HOST_GAP_EVERY", "0");
    HostGapProfiler zero;
    require(zero.every == 300, "EVERY: cadence changed by 0");
    SET_ENV("STRATA_HOST_GAP_EVERY", "x");
    HostGapProfiler junk;
    require(junk.every == 300, "EVERY: cadence changed by garbage");
    SET_ENV("STRATA_HOST_GAP", "yes");
    HostGapProfiler not_one;
    require(!not_one.on, "toggle: value other than 1 enabled");
    UNSET_ENV("STRATA_HOST_GAP_EVERY");
}

// Plain accumulation, the bounds guard, and the idempotent stop of the RAII timer.
void test_accumulate_and_timer() {
    SET_ENV("STRATA_HOST_GAP", "1");
    HostGapProfiler p;
    p.record(strata::core::kGapRound, 1000);
    p.record(strata::core::kGapRound, 2000);
    p.record(strata::core::kGapHostWait, 7);
    p.record(-1, 5);                     // out of range: dropped, never a write past the arrays
    p.record(strata::core::kGapCount, 5);
    require(p.ns[strata::core::kGapRound].load() == 3000, "round: sum wrong");
    require(p.cnt[strata::core::kGapRound].load() == 2, "round: count wrong");
    require(p.ns[strata::core::kGapHostWait].load() == 7, "host_wait: sum wrong");
    require(p.ns[0].load() != 5 || strata::core::kGapRound == 0, "bounds: negative stage wrote");

    // The first GapTimer here constructs the lazily-created global profiler, which reads the env we set above.
    auto& g = HostGapProfiler::global();
    require(g.on, "global: env toggle missed");
    {
        GapTimer t(strata::core::kGapStep);
        spin_ms(2.0);
        t.stop();
        t.stop();                        // idempotent: the second stop records nothing
    }
    require(g.cnt[strata::core::kGapStep].load() == 1, "timer: double stop recorded twice");
    require(g.ns[strata::core::kGapStep].load() >= 1000000ull, "timer: 2 ms spin recorded under 1 ms");
    {
        GapTimer t(strata::core::kGapCommit);   // destructor path records too
    }
    require(g.cnt[strata::core::kGapCommit].load() == 1, "timer: destructor did not record");
}

// The report cadence counts windows; report() empties every accumulator, so a printed total is never doubled.
void test_cadence_and_reset() {
    SET_ENV("STRATA_HOST_GAP", "1");
    HostGapProfiler p;
    p.every = 3;
    p.record(strata::core::kGapVerify, 500000000ull);   // 500000 us over the window it belongs to
    p.note_window();
    p.note_window();
    require(p.windows.load() == 2, "cadence: window count wrong before the tick");
    uint64_t ns_before = p.ns[strata::core::kGapVerify].load();
    p.note_window();                                    // the third window triggers the report
    require(p.windows.load() == 0, "cadence: windows not reset by the report");
    require(p.ns[strata::core::kGapVerify].load() == 0 && ns_before == 500000000ull, "cadence: ns not reset");
    require(p.cnt[strata::core::kGapVerify].load() == 0, "cadence: cnt not reset");

#if !defined(_WIN32)
    // Pin the printed line's shape: stage name, the | total trailer, and that an empty stage is left out.
    HostGapProfiler::global().record(strata::core::kGapSampler, 1500);
    HostGapProfiler::global().note_window();            // cadence 300: no report yet
    const int saved = ::dup(2);
    const int fd = ::open("/tmp/host_gap_test.err", O_WRONLY | O_CREAT | O_TRUNC, 0644);
    require(fd >= 0 && saved >= 0, "capture: redirect setup");
    ::dup2(fd, 2);
    ::close(fd);
    HostGapProfiler::global().every = 1;                // window #300? no — force the next note to report
    HostGapProfiler::global().report();                 // prints sampler, never verify/round/step (count 0)
    ::fflush(stderr);
    ::dup2(saved, 2);
    ::close(saved);
    FILE* f = std::fopen("/tmp/host_gap_test.err", "rb");
    require(f != nullptr, "capture: file missing");
    std::string all;
    char buf[256];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) all.append(buf, n);
    std::fclose(f);
    require(all.find("strata host gap") != std::string::npos, "print: header missing");
    // Entry shape is " <stage> <us>/<n>" — match the stage with its number so the header's own words cannot match.
    require(std::regex_search(all, std::regex(" sampler [0-9]")), "print: recorded stage missing");
    require(!std::regex_search(all, std::regex(" verify [0-9]")), "print: empty stage printed");
    require(!std::regex_search(all, std::regex(" round [0-9]")), "print: empty stage printed (round)");
    require(all.find("| total") != std::string::npos, "print: total trailer missing");
    std::remove("/tmp/host_gap_test.err");
#endif
}

}  // namespace

int main() {
    try {
        test_off_is_inert();
        test_env_parsing();
        test_accumulate_and_timer();
        test_cadence_and_reset();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: host_gap_test: " << e.what() << "\n";
        return 1;
    }
    std::cout << "PASS: host_gap_test\n";
    return 0;
}
