// tests/platform/thread_stack_test.cpp - host-only unit test for the static-TLS thread stack guard
// (strata/platform/thread_stack.hpp, jesdga95/basalt@003e693c ported as 7d8f78).
//
// The test binary declares a 4 MiB `thread_local` scratch - the same shape as the CPU expert kernels' pool.cpp
// scratch - so its own PT_TLS makes the arithmetic visible: with the default thread stack pushed down to 3 MiB,
// a TLS-blind raise leaves the pool's threads barely any usable stack.  Checks:
//   1. the wanted-size math: TLS + 64 KiB + 2 MiB, floored at the minimum, rounded to a page
//   2. static_tls_bytes() sees the program's own PT_TLS (>= the 4 MiB scratch)
//   3. ensure_thread_stack_covers_tls() raises the default above TLS + 64 KiB + 2 MiB
//   4. a thread spawned after the raise actually uses > 1.6 MiB of deep stack (which the 3 MiB default with this
//      test's 4 MiB TLS could not survive) and touches its TLS scratch
//
// Planted negative controls:
//   -DSTRATA_NEGCTL_TLS_IGNORED : wanted ignores the TLS segment => checks 1-3 and the thread's deep stack MUST
//                                 fail (RED) - the raise stops being enough for a TLS-heavy program.
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE 1   // pthread_getattr_default_np used directly below
#endif
#include "strata/platform/thread_stack.hpp"

#include <cstdio>
#include <cstring>

#if defined(__linux__) && defined(__GLIBC__) && !defined(__ANDROID__)
#include <pthread.h>
#include <unistd.h>
#endif

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

// The pool.cpp shape: a thread_local scratch big enough that static TLS eats a 3 MiB default stack.  Touched in
// main and in the worker so it cannot be optimised out of the program's PT_TLS.
thread_local unsigned char g_tls_scratch[4u << 20];

constexpr std::size_t kDefaultUnderTest = 3u << 20;   // 3 MiB: what a TLS-blind world hands the pool's threads

#if defined(__linux__) && defined(__GLIBC__) && !defined(__ANDROID__)
__attribute__((noinline)) long descend(int depth) {
    volatile unsigned char frame[4096];
    frame[0] = static_cast<unsigned char>(depth);
    frame[4095] = static_cast<unsigned char>(depth * 3 + 1);
    const long own = frame[0] + frame[4095];
    if (depth <= 0) return own;
    return own + descend(depth - 1);
}

void* worker(void* arg) {
    g_tls_scratch[0] = 0x5a;                       // touch the thread's own static TLS
    g_tls_scratch[sizeof g_tls_scratch - 1] = 0xa5;
    // 420 frames of 4 KiB = 1.64 MiB of real stack depth: fine in the 2 MiB the fix promises, not fine in the
    // (3 MiB - 4 MiB TLS) a raised-less thread would have.
    const long sum = descend(420);
    *static_cast<long*>(arg) = sum + g_tls_scratch[0];
    return nullptr;
}
#endif

}  // namespace

int main() {
#if !defined(__linux__) || !defined(__GLIBC__) || defined(__ANDROID__)
    std::puts("not Linux/glibc: nothing to do, skipped");
    return 0;
#else
    using strata::platform::static_tls_bytes;
    using strata::platform::thread_stack_wanted;
    using strata::platform::ensure_thread_stack_covers_tls;

    g_tls_scratch[1] = 1;   // keep the scratch referenced from the main thread too

    // 1. the wanted-size math, independent of what this program's TLS happens to be
    const std::size_t tls = static_tls_bytes();
    const std::size_t wanted = thread_stack_wanted(tls);
    check(wanted >= tls + (64u << 10) + (2u << 20), "wanted covers TLS, the TCB surplus, and the usable 2 MiB");
    const long page = sysconf(_SC_PAGESIZE);
    check(page <= 1 || wanted % static_cast<std::size_t>(page) == 0, "wanted is a multiple of the page");
    const long min_sc = sysconf(_SC_THREAD_STACK_MIN);
    check(min_sc <= 0 || wanted >= static_cast<std::size_t>(min_sc), "wanted is at least _SC_THREAD_STACK_MIN");
    check(thread_stack_wanted(0) >= (2u << 20), "a TLS-free program still gets 2 MiB");
    const std::size_t sat = thread_stack_wanted(static_cast<std::size_t>(-1));
    check(sat >= (2u << 20) && (page <= 1 || sat % static_cast<std::size_t>(page) == 0),
          "overflowing tls_bytes saturates cleanly without wrapping around");

    // 2. the program sees its own static TLS: the 4 MiB scratch is in the executable's PT_TLS
    check(tls >= sizeof g_tls_scratch, "static_tls_bytes() covers this test's own thread_local scratch");

    // 3. push the default down, raise it back, and it must clear TLS + surplus + 2 MiB
    pthread_attr_t a;
    if (pthread_getattr_default_np(&a) != 0) { std::perror("pthread_getattr_default_np"); return 1; }
    if (pthread_attr_setstacksize(&a, kDefaultUnderTest) != 0 ||
        pthread_setattr_default_np(&a) != 0) {
        std::fprintf(stderr, "FAIL: the test cannot push the default stack down to 3 MiB\n");
        pthread_attr_destroy(&a);
        return 1;
    }
    std::size_t lowered = 0;
    (void) pthread_attr_getstacksize(&a, &lowered);
    pthread_attr_destroy(&a);
    check(lowered == kDefaultUnderTest, "the default sits at the 3 MiB the test set (a skipped floor makes the "
                                        "raise assertion pass for the wrong reason)");
    ensure_thread_stack_covers_tls();
    pthread_attr_t b;
    if (pthread_getattr_default_np(&b) != 0) { std::perror("pthread_getattr_default_np"); return 1; }
    std::size_t now = 0;
    (void) pthread_attr_getstacksize(&b, &now);
    pthread_attr_destroy(&b);
    check(now >= tls + (64u << 10) + (2u << 20), "the raised default keeps 2 MiB usable above this program's TLS");

    // 4. the thread the raised default actually spawns uses deep stack and its TLS scratch without faulting
    long got = 0;
    pthread_t t;
    const int rc = pthread_create(&t, nullptr, worker, &got);
    check(rc == 0, "the thread spawns at all (a too-small stack for the TLS refuses it)");
    if (rc == 0) {
        pthread_join(t, nullptr);
        check(got > 0x5a, "the worker ran its deep frames and touched its TLS scratch");
    }

    std::printf("thread_stack_test: tls=%zu wanted=%zu default_after=%zu -> %s\n", tls, wanted, now,
                g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
#endif
}
