// include/strata/platform/thread_stack.hpp - keep 2 MiB of usable stack above the static TLS on every thread.
//
// glibc lays a thread's static TLS block inside the thread's stack mapping, below the thread pointer, so a new
// thread can use its stack size minus the program's static TLS.  The CPU expert kernels keep their scratch in
// `thread_local` arrays (src/kernels/cpu/pool.cpp: `thread_local float gbuf[MAXT][FF], ubuf[MAXT][FF]`), and with
// RLIMIT_STACK unlimited (Docker's default) glibc's default thread stack is small: with a large PT_TLS segment a
// new thread starts with a few KiB of usable stack and the first frame of any depth faults on entry
// (basalt #5195; fix jesdga95/basalt@003e693c, MIT, ported here as 7d8f78).  Raising the DEFAULT stack size covers
// every spawn site (the CPU pool, the direct-file pools, poly's workers, the watchdog) without touching any of
// them.  Nothing to do on other systems, where TLS is not inside the stack.
#pragma once

#include <cstddef>
#include <limits>

#if defined(__linux__) && defined(__GLIBC__) && !defined(__ANDROID__)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE   // pthread_getattr_default_np / pthread_setattr_default_np are GNU extensions
#endif
#include <link.h>     // dl_iterate_phdr, PT_TLS
#include <pthread.h>
#include <unistd.h>   // sysconf: _SC_PAGESIZE, _SC_THREAD_STACK_MIN
#endif

namespace strata::platform {

/// The program's own static TLS segment in bytes (the first PT_TLS in the process image), 0 where the OS does not
/// lay TLS inside the thread stack.  Read from the program header so later `thread_local` growth is covered too.
inline std::size_t static_tls_bytes() {
#if defined(__linux__) && defined(__GLIBC__) && !defined(__ANDROID__)
    struct Ctx { std::size_t bytes = 0; } ctx;
    dl_iterate_phdr([](dl_phdr_info* info, std::size_t, void* data) -> int {
        for (int i = 0; i < info->dlpi_phnum; ++i) {
            if (info->dlpi_phdr[i].p_type == PT_TLS) {
                auto& total = static_cast<Ctx*>(data)->bytes;
                const std::size_t add = static_cast<std::size_t>(info->dlpi_phdr[i].p_memsz);
                total = (add > std::numeric_limits<std::size_t>::max() - total)
                        ? std::numeric_limits<std::size_t>::max()
                        : total + add;
            }
        }
        return 0;
    }, &ctx);
    return ctx.bytes;
#else
    return 0;
#endif
}

/// The stack size a thread needs so `tls_bytes` of static TLS still leaves 2 MiB of usable stack: the TLS block,
/// 64 KiB for the TCB and glibc's surplus, and the 2 MiB (jesdga95/basalt@003e693c).  Floored at the thread stack
/// minimum (glibc's PTHREAD_STACK_MIN _is_ sysconf(_SC_THREAD_STACK_MIN) on modern glibc, so the runtime query
/// covers both spellings) and rounded up to a page, the way pthread_attr_setstacksize requires.
inline std::size_t thread_stack_wanted(std::size_t tls_bytes) {
    constexpr std::size_t kOverhead = (64u << 10) + (2u << 20);
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
#if defined(STRATA_NEGCTL_TLS_IGNORED)   // planted break (7d8f78 negctl): size as if the program had no static TLS
    std::size_t wanted = kOverhead;
    (void) tls_bytes;
#else
    std::size_t wanted = (tls_bytes > kMax - kOverhead) ? kMax : tls_bytes + kOverhead;
#endif
#if defined(PTHREAD_STACK_MIN) && !defined(__GLIBC__)
    if (wanted < static_cast<std::size_t>(PTHREAD_STACK_MIN)) wanted = static_cast<std::size_t>(PTHREAD_STACK_MIN);
#endif
#if defined(__linux__) && defined(__GLIBC__) && !defined(__ANDROID__)
    const long min_sc = sysconf(_SC_THREAD_STACK_MIN);   // glibc's PTHREAD_STACK_MIN, at runtime
    if (min_sc > 0 && wanted < static_cast<std::size_t>(min_sc)) wanted = static_cast<std::size_t>(min_sc);
    const long page = sysconf(_SC_PAGESIZE);
    if (page > 1) {
        const std::size_t p = static_cast<std::size_t>(page);
        if (wanted <= kMax - (p - 1u))
            wanted = (wanted + p - 1u) / p * p;
        else
            wanted = kMax - (kMax % p);
    }
#endif
    return wanted;
}

/// Raises the default stack size of threads started after this call so each keeps 2 MiB of usable stack above the
/// program's static TLS.  Call once at startup, before the first thread starts.  Nothing on other systems.
inline void ensure_thread_stack_covers_tls() {
#if defined(__linux__) && defined(__GLIBC__) && !defined(__ANDROID__)
    pthread_attr_t a;
    if (pthread_getattr_default_np(&a) != 0) return;
    std::size_t stack = 0;
    (void) pthread_attr_getstacksize(&a, &stack);
    const std::size_t wanted = thread_stack_wanted(static_tls_bytes());
    if (stack < wanted) {
        (void) pthread_attr_setstacksize(&a, wanted);
        (void) pthread_setattr_default_np(&a);
    }
    pthread_attr_destroy(&a);
#endif
}

}  // namespace strata::platform
