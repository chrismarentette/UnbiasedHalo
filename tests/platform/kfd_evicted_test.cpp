// tests/platform/kfd_evicted_test.cpp - id:0b19bc: mock-sysfs test for strata::platform::kfd_evicted_ms
// (include/strata/platform/kfd.hpp), the /health + /metrics observable ported from PR #3913.
//
// Builds a fake /sys/class/kfd/kfd/proc tree in a temporary directory and pins:
//   * the max() rule over the stats_* directories (one pause counted by every GPU - the review note on
//     id:0b19bc keeps the aggregation at max(), not sum; a single-PID machine makes them equal, a
//     multi-GPU box makes the difference real);
//   * the omission (-1) for a non-KFD pid, a stats directory without its counter file, and unparsable
//     content - the reader never claims a 0 the kernel did not report;
//   * the Python reference pair (250 vs 7 -> 250) from PR #3913's serve/test_server.py, in C++.
// Host-only: writes a temporary directory, touches no GPU, no /sys, and no root.
#include "strata/platform/kfd.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#if !defined(_WIN32)
#include <unistd.h>
#endif

static int failures = 0;

static void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

int main() {
#if defined(_WIN32)
    std::fprintf(stderr, "kfd_evicted_test: no KFD on Windows, nothing to test (skip)\n");
    return 77;
#else
    using strata::platform::kfd_evicted_ms;
    require(kfd_evicted_ms(0) == -1, "pid 0 has no KFD entry");
    require(kfd_evicted_ms(-3) == -1, "a negative pid reads nothing");

    char tmpl[] = "/tmp/kfd_evicted_test_XXXXXX";
    const char* root_c = mkdtemp(tmpl);
    require(root_c != nullptr, "mkdtemp for the mock sysfs root");
    if (root_c == nullptr) return 1;
    const std::filesystem::path root(root_c);
    const long long pid = 4242;

    // not a KFD process: no <root>/<pid> directory at all -> omitted (-1), never 0
    require(kfd_evicted_ms(pid, root_c) == -1, "a missing stats directory omits the field");

    auto write_ms = [&](const char* gpu, const std::string& text) {
        const std::filesystem::path d = root / std::to_string(pid) / (std::string("stats_") + gpu);
        std::filesystem::create_directories(d);
        std::ofstream(d / "evicted_ms") << text;
    };
    write_ms("1001", "250\n");
    require(kfd_evicted_ms(pid, root_c) == 250, "one GPU reports its counter");
    write_ms("1002", "7\n");
    require(kfd_evicted_ms(pid, root_c) == 250, "the largest counter wins (max, not sum: 250, not 257)");

    // a stats directory without its counter file is not a zero: the field stays omitted
    const std::filesystem::path broken = root / std::to_string(pid) / "stats_1003";
    std::filesystem::create_directories(broken);
    require(kfd_evicted_ms(pid, root_c) == -1, "an unreadable counter omits the field");
    std::ofstream(broken / "evicted_ms") << "not-a-number\n";
    require(kfd_evicted_ms(pid, root_c) == -1, "unparsable content omits the field");
    std::ofstream(broken / "evicted_ms") << "12\n";
    require(kfd_evicted_ms(pid, root_c) == 250, "the max rule holds again once every counter reads");

    std::filesystem::remove_all(root);
    if (failures == 0)
        std::printf("kfd_evicted_test: PASS (mock sysfs: max over stats_*, omission on missing/unparsable)\n");
    return failures == 0 ? 0 : 1;
#endif
}
