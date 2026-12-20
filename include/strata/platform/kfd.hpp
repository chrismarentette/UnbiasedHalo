// include/strata/platform/kfd.hpp - id:0b19bc (Linux HIP verify-window work): the C++ port of the
// kfd_evicted_ms helper upstream shipped for its Python front end in PR #3913 (serve/server.py).
//
// /sys/class/kfd/kfd/proc/<pid>/stats_<gpu_id>/evicted_ms counts the milliseconds the amdgpu driver has
// kept this process's GPU queues evicted.  An eviction stops the queues of EVERY GPU of the process, so
// each GPU counts the same pause: the largest counter, not the sum (id:0b19bc review note: a process has
// one stats_<pasid> directory, max() over the stats_* directories is the pause; the mock-sysfs test in
// tests/platform/kfd_evicted_test.cpp pins the rule).  A value that GROWS during a stall is the kernel
// invalidating host memory the GPU reads (docs/AMD_HIP.md, #4862/#4866), not a hang - and per the #4866
// caveat KFD adds the time only when the queues come back, so a soak gate checks zero GROWTH, never an
// absolute 0 (a process stuck >90 s reports its last resumed value while stuck).
//
// -1 wherever it cannot be read - Windows, a kernel without the KFD stats, or a container with its own
// PID namespace (the directory is named by the HOST pid): callers omit the field rather than claim a 0
// the kernel never reported.
#pragma once

#include <cstdio>
#include <cstdint>
#include <string>

#if !defined(_WIN32)
#include <dirent.h>
#endif

namespace strata::platform {

/// Milliseconds the driver has kept the GPU queues of `pid` evicted: the MAX over
/// `<root>/<pid>/stats_*/evicted_ms`.  -1 when there is no number to report: no such directory (not a
/// KFD process, or a PID namespace of its own), a stats directory without a readable counter file, or
/// unparsable content.  `root` is a parameter so the mock-sysfs test can drive it without /sys.
inline long long kfd_evicted_ms(long long pid, const char* root = "/sys/class/kfd/kfd/proc") {
#if defined(_WIN32)
    (void) pid;
    (void) root;
    return -1;   // no KFD on Windows
#else
    if (pid <= 0) return -1;
    const std::string pid_dir = std::string(root) + "/" + std::to_string(pid);
    DIR* d = opendir(pid_dir.c_str());
    if (d == nullptr) return -1;
    long long best = -1;
    bool bad = false;
    while (const dirent* e = readdir(d)) {
        const std::string name = e->d_name;
        if (name.rfind("stats_", 0) != 0) continue;
        FILE* in = std::fopen((pid_dir + "/" + name + "/evicted_ms").c_str(), "r");
        if (in == nullptr) { bad = true; break; }   // a stats dir whose counter cannot be read is not a zero
        long long v = -1;
        const int got = std::fscanf(in, "%lld", &v);
        std::fclose(in);
        if (got != 1 || v < 0) { bad = true; break; }
        if (v > best) best = v;
    }
    closedir(d);
    return bad ? -1 : best;
#endif
}

}  // namespace strata::platform
